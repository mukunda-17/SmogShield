"""FastAPI entry point: routes, security headers, rate limiting and dependency wiring."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.agent import SmogAgent
from app.air_quality import AirDataError, AirQualityClient
from app.config import Settings
from app.llm import GeminiClient
from app.models import AgentRunRequest, KillSwitchRequest
from app.safety import KillSwitch, RateLimiter, RunRegistry

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "geolocation=(self), camera=(), microphone=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}


def create_app(settings: Settings | None = None, http: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = http or httpx.AsyncClient(timeout=httpx.Timeout(12.0), headers={"User-Agent": "SmogShield/1.0"})
        air = AirQualityClient(client)
        llm = GeminiClient(client, settings.gemini_api_key, settings.gemini_model) if settings.llm_available else None
        app.state.air = air
        app.state.agent = SmogAgent(air, app.state.kill_switch, app.state.runs,
                                    settings.agent_max_steps, settings.agent_timeout_seconds, llm)
        yield
        if http is None:
            await client.aclose()

    app = FastAPI(title="SmogShield", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.state.kill_switch = KillSwitch(settings.agent_enabled)
    app.state.runs = RunRegistry()
    app.state.limiter = RateLimiter(settings.rate_limit_per_minute)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.method == "POST":
            length = request.headers.get("content-length", "0")
            if not length.isdigit() or int(length) > 8_192:
                return JSONResponse({"detail": "Request too large"}, status_code=413)
            client_ip = request.client.host if request.client else "unknown"
            if not app.state.limiter.allow(client_ip):
                return JSONResponse({"detail": "Too many requests, please wait a minute."}, status_code=429)
        response = await call_next(request)
        for key, value in SECURITY_HEADERS.items():
            response.headers.setdefault(key, value)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "agent_enabled": app.state.kill_switch.enabled,
            "llm": "gemini" if settings.llm_available else "rule-based",
        }

    @app.get("/api/geocode")
    async def geocode(q: str = Query(min_length=2, max_length=80)) -> dict:
        clean = "".join(ch for ch in q if ch.isprintable()).strip()
        try:
            return {"results": await app.state.air.geocode(clean)}
        except AirDataError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.post("/api/agent/run")
    async def run_agent(body: AgentRunRequest) -> dict:
        return await app.state.agent.run(str(body.run_id), body.profile)

    @app.post("/api/agent/runs/{run_id}/cancel")
    async def cancel_run(run_id: UUID) -> dict:
        app.state.runs.cancel(str(run_id))
        return {"run_id": str(run_id), "cancelled": True}

    @app.post("/api/admin/kill-switch")
    async def kill_switch(body: KillSwitchRequest, x_admin_token: str = Header(default="")) -> dict:
        token = settings.admin_token
        if not token:
            raise HTTPException(status_code=404, detail="Not found")
        if not hmac.compare_digest(x_admin_token.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="Unauthorized")
        app.state.kill_switch.set(body.enabled, "Disabled by operator")
        return {"agent_enabled": app.state.kill_switch.enabled}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
