"""FastAPI entry point: routes, security headers, rate limiting and dependency wiring."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.agent import SmogAgent
from app.air_quality import AirDataError, AirQualityClient
from app.config import Settings
from app.llm import GeminiClient
from app.models import AgentRunRequest, KillSwitchRequest
from app.planner import JSON
from app.safety import KillSwitch, RateLimiter, RunRegistry

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
MAX_BODY_BYTES = 8_192
UPSTREAM_TIMEOUT_SECONDS = 12.0
USER_AGENT = f"SmogShield/{__version__}"

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(self), camera=(), microphone=(), payment=(), usb=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Strict-Transport-Security": "max-age=63072000; includeSubDomains",
}

CallNext = Callable[[Request], Awaitable[Response]]


def _client_ip(request: Request) -> str:
    """Best-effort client address (proxy headers are resolved by uvicorn --proxy-headers)."""
    return request.client.host if request.client else "unknown"


def _install_guard(app: FastAPI) -> None:
    """Body-size cap and rate limit for API writes; security headers on every response."""

    @app.middleware("http")
    async def guard(request: Request, call_next: CallNext) -> Response:
        if request.url.path.startswith("/api/") and request.method == "POST":
            length = request.headers.get("content-length", "0")
            if not length.isdigit() or int(length) > MAX_BODY_BYTES:
                return JSONResponse({"detail": "Request too large"}, status_code=413)
            if not app.state.limiter.allow(_client_ip(request)):
                return JSONResponse({"detail": "Too many requests, please wait a minute."}, status_code=429)
        response = await call_next(request)
        for key, value in SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response


def _register_api(app: FastAPI, settings: Settings) -> None:
    """Public API: health, geocoding, agent run and per-run STOP."""

    @app.get("/api/health")
    async def health() -> JSON:
        """Liveness plus which policy the agent will use."""
        return {
            "status": "ok",
            "version": __version__,
            "agent_enabled": app.state.kill_switch.enabled,
            "llm": "gemini" if settings.llm_available else "rule-based",
        }

    @app.get("/api/geocode")
    async def geocode(q: Annotated[str, Query(min_length=2, max_length=80)]) -> JSON:
        """Search places by name."""
        clean = "".join(ch for ch in q if ch.isprintable()).strip()
        try:
            return {"results": await app.state.air.geocode(clean)}
        except AirDataError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.post("/api/agent/run")
    async def run_agent(body: AgentRunRequest) -> JSON:
        """Run the agent for one household."""
        result: JSON = await app.state.agent.run(str(body.run_id), body.profile)
        return result

    @app.post("/api/agent/runs/{run_id}/cancel")
    async def cancel_run(run_id: UUID) -> JSON:
        """Per-run kill switch: the agent stops within ~250 ms."""
        app.state.runs.cancel(str(run_id))
        return {"run_id": str(run_id), "cancelled": True}


def _register_admin(app: FastAPI, settings: Settings) -> None:
    """Operator-only global kill switch (hidden unless ADMIN_TOKEN is configured)."""

    @app.post("/api/admin/kill-switch")
    async def kill_switch(body: KillSwitchRequest, x_admin_token: Annotated[str, Header()] = "") -> JSON:
        """Turn the agent on or off for everyone."""
        token = settings.admin_token
        if not token:
            raise HTTPException(status_code=404, detail="Not found")
        if not hmac.compare_digest(x_admin_token.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="Unauthorized")
        app.state.kill_switch.set(enabled=body.enabled, reason="Disabled by operator")
        return {"agent_enabled": app.state.kill_switch.enabled}


def _register_static(app: FastAPI) -> None:
    """Serve the single-page UI."""
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")


def create_app(settings: Settings | None = None, http: httpx.AsyncClient | None = None) -> FastAPI:
    """Build the app. Tests inject `settings` and a mock `http` client; production uses env vars.

    Args:
        settings: Configuration; read from the environment when omitted.
        http: Shared HTTP client; one is created (and closed on shutdown) when omitted.
    """
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = http or httpx.AsyncClient(
            timeout=httpx.Timeout(UPSTREAM_TIMEOUT_SECONDS), headers={"User-Agent": USER_AGENT}
        )
        air = AirQualityClient(client)
        llm = GeminiClient(client, settings.gemini_api_key, settings.gemini_model) if settings.llm_available else None
        app.state.air = air
        app.state.agent = SmogAgent(
            air,
            app.state.kill_switch,
            app.state.runs,
            max_steps=settings.agent_max_steps,
            timeout_seconds=settings.agent_timeout_seconds,
            llm=llm,
        )
        yield
        if http is None:
            await client.aclose()

    app = FastAPI(
        title="SmogShield",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.kill_switch = KillSwitch(enabled=settings.agent_enabled)
    app.state.runs = RunRegistry()
    app.state.limiter = RateLimiter(settings.rate_limit_per_minute)

    _install_guard(app)
    _register_api(app, settings)
    _register_admin(app, settings)
    _register_static(app)
    return app


app = create_app()
