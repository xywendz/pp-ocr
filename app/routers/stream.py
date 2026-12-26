from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..auth import UNAUTHORIZED_DETAIL, ws_auth_required
from ..services.frame_pipeline import FramePipeline, parse_frame

logger = logging.getLogger(__name__)

router = APIRouter(tags=["stream"])


async def _send_safe(websocket: WebSocket, message: dict) -> None:
    try:
        await websocket.send_json(message)
    except Exception:
        logger.debug("WebSocket 控制消息发送失败", exc_info=True)


@router.websocket("/v1/stream/ocr")
async def stream_ocr(websocket: WebSocket):
    settings = websocket.app.state.settings
    pipeline: FramePipeline = websocket.app.state.frame_pipeline

    if not ws_auth_required(websocket, settings.auth_token):
        await websocket.close(code=1008, reason=UNAUTHORIZED_DETAIL)
        return

    if not pipeline.can_accept():
        await websocket.close(code=1013, reason="服务连接数已达上限")
        return

    await websocket.accept()
    conn_id = pipeline.register(websocket)

    async def _heartbeat() -> None:
        while True:
            await asyncio.sleep(max(1, settings.ws_ping_interval))
            await _send_safe(websocket, {"type": "stats", **pipeline.stats()})

    heartbeat = asyncio.create_task(_heartbeat())
    try:
        await _send_safe(
            websocket,
            {
                "type": "hello",
                "protocol_version": 1,
                "max_frame_bytes": settings.ws_max_frame_bytes,
                "config": pipeline.get_config(conn_id),
            },
        )
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            payload = message.get("bytes")
            if payload is not None:
                try:
                    packet = parse_frame(payload, settings.ws_max_frame_bytes)
                except ValueError as exc:
                    await _send_safe(
                        websocket, {"type": "error", "code": "bad_frame", "detail": str(exc)}
                    )
                    continue
                pipeline.submit(conn_id, packet)
                continue
            text = message.get("text")
            if text is not None:
                try:
                    control = json.loads(text)
                except json.JSONDecodeError:
                    await _send_safe(
                        websocket, {"type": "error", "code": "bad_json", "detail": "控制消息不是合法 JSON"}
                    )
                    continue
                if not isinstance(control, dict):
                    continue
                kind = control.get("type")
                if kind == "config":
                    config = pipeline.set_config(conn_id, control.get("config") or control)
                    await _send_safe(websocket, {"type": "config_ack", "config": config})
                elif kind == "ping":
                    await _send_safe(websocket, {"type": "pong", **pipeline.stats()})
                elif kind == "stats":
                    await _send_safe(websocket, {"type": "stats", **pipeline.stats()})
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("WebSocket 连接异常")
    finally:
        heartbeat.cancel()
        pipeline.unregister(conn_id)
