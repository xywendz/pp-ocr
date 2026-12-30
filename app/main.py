from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

if __package__ in (None, ""):
    # 允许直接运行 python app/main.py（含 IDE 调试本文件）
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "app"

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .auth import PUBLIC_API_PATHS, http_auth_required, unauthorized_response
from .config import get_settings
from .routers import analyze, health, stream
from .services.analysis_service import AnalysisService
from .services.frame_pipeline import FramePipeline
from .services.merge_service import MergeService
from .services.model_manager import ModelManager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.uvicorn_log_level().upper())

    manager = ModelManager(settings)
    app.state.settings = settings
    app.state.models = manager
    app.state.analysis = AnalysisService(settings, manager, MergeService())
    app.state.frame_pipeline = FramePipeline(settings, app.state.analysis)

    try:
        manager.load()
    except Exception as exc:
        logger.error("模型加载失败，服务将以不可用状态启动: %s", exc)

    try:
        yield
    finally:
        app.state.frame_pipeline.shutdown()


app = FastAPI(title="PP-OCR API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_log_middleware(request: Request, call_next):
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.exception(
            "HTTP请求异常 method=%s path=%s elapsed_ms=%.2f",
            request.method,
            request.url.path,
            elapsed_ms,
        )
        raise
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "HTTP请求 method=%s path=%s status=%d elapsed_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    # 页面、静态资源、健康检查、OpenAPI 与公开监控接口保持公开，仅保护其余 /v1/* 接口
    settings = getattr(request.app.state, "settings", None) or get_settings()
    path = request.url.path.rstrip("/") or "/"
    if (
        settings.auth_token
        and path.startswith("/v1/")
        and path not in PUBLIC_API_PATHS
        and not http_auth_required(request, settings.auth_token)
    ):
        return unauthorized_response()
    return await call_next(request)


# CORS 后注册，使其位于中间件栈最外层，保证预检 OPTIONS 不被鉴权拦截
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(health.router)
app.include_router(analyze.router)
app.include_router(stream.router)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/stream", include_in_schema=False)
def stream_page():
    return FileResponse(str(STATIC_DIR / "stream.html"))


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("未处理异常: %s", exc)
    return JSONResponse(status_code=500, content={"detail": f"服务内部错误: {exc}"})


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        log_level=settings.log_level,
    )
