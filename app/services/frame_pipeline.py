from __future__ import annotations

import asyncio
import logging
import struct
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from fastapi import WebSocket

from ..config import Settings
from .analysis_service import AnalysisService

logger = logging.getLogger(__name__)

HEADER = struct.Struct(">2sBBQQHI6s")
MAGIC = b"PO"
VERSION = 1

FLAG_JPEG = 0x01
MODE_MASK = 0x06
MODE_OCR = 0x00
MODE_ANALYZE = 0x02
MODE_LAYOUT = 0x04
FLAG_ORIENTATION = 0x08
FLAG_SKIP_ORIENTATION = 0x10

MODE_NAMES = {
    MODE_OCR: "ocr",
    MODE_ANALYZE: "analyze",
    MODE_LAYOUT: "layout",
}
MODE_CODES = {name: code for code, name in MODE_NAMES.items()}
CONFIG_KEYS = {
    "mode": ("mode",),
    "enable_orientation": ("bool",),
    "ocr_threshold": ("float",),
    "layout_threshold": ("float",),
    "return_markdown": ("bool",),
    "include_regions": ("bool",),
}


@dataclass
class FramePacket:
    frame_id: int
    capture_ts_ms: int
    quality_score: int
    flags: int
    payload: bytes
    recv_ts_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    recv_perf: float = field(default_factory=time.perf_counter)


def parse_frame(data: bytes, max_bytes: int) -> FramePacket:
    if len(data) < HEADER.size:
        raise ValueError(f"帧头不完整，至少需要 {HEADER.size} 字节")
    magic, version, flags, frame_id, capture_ts_ms, quality_score, jpeg_len, _ = (
        HEADER.unpack_from(data)
    )
    if magic != MAGIC:
        raise ValueError("帧头魔数错误")
    if version != VERSION:
        raise ValueError(f"不支持的协议版本: {version}")
    if not flags & FLAG_JPEG:
        raise ValueError("仅支持 JPEG 帧")
    body_len = len(data) - HEADER.size
    if jpeg_len != body_len:
        raise ValueError(f"帧长度不匹配: 头声明 {jpeg_len}，实际 {body_len}")
    if body_len == 0 or body_len > max_bytes:
        raise ValueError(f"帧大小超出限制: {body_len} 字节")
    payload = data[HEADER.size :]
    if payload[:2] != b"\xff\xd8":
        raise ValueError("JPEG 数据无效")
    return FramePacket(
        frame_id=frame_id,
        capture_ts_ms=capture_ts_ms,
        quality_score=quality_score,
        flags=flags,
        payload=payload,
    )


def pack_frame(
    payload: bytes,
    frame_id: int,
    capture_ts_ms: int,
    quality_score: int = 0,
    mode: str = "analyze",
    orientation: bool = False,
    skip_orientation: bool = False,
) -> bytes:
    flags = (
        FLAG_JPEG
        | MODE_CODES[mode]
        | (FLAG_ORIENTATION if orientation else 0)
        | (FLAG_SKIP_ORIENTATION if skip_orientation else 0)
    )
    return HEADER.pack(
        MAGIC,
        VERSION,
        flags,
        frame_id,
        capture_ts_ms,
        min(max(int(quality_score), 0), 65535),
        len(payload),
        b"\x00" * 6,
    ) + payload


@dataclass
class _Session:
    conn_id: str
    websocket: WebSocket
    loop: asyncio.AbstractEventLoop
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    lock: threading.Lock = field(default_factory=threading.Lock)
    pending: Optional[FramePacket] = None
    running: bool = False
    active: bool = True
    dropped: int = 0
    processed: int = 0
    config: Dict[str, Any] = field(default_factory=dict)


class FramePipeline:
    """Latest-wins WebSocket frame pipeline: in-memory only, no files on disk."""

    def __init__(self, settings: Settings, analysis: AnalysisService):
        self.settings = settings
        self.analysis = analysis
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, settings.ws_workers),
            thread_name_prefix="ocr-ws",
        )
        self._sessions: Dict[str, _Session] = {}
        self._sessions_lock = threading.Lock()
        self._dropped_total = 0
        self._processed_total = 0
        self._counters_lock = threading.Lock()

    def can_accept(self) -> bool:
        with self._sessions_lock:
            return len(self._sessions) < self.settings.ws_max_connections

    def register(self, websocket: WebSocket) -> str:
        conn_id = uuid.uuid4().hex
        session = _Session(conn_id, websocket, asyncio.get_running_loop())
        with self._sessions_lock:
            self._sessions[conn_id] = session
        return conn_id

    def unregister(self, conn_id: str) -> None:
        with self._sessions_lock:
            session = self._sessions.pop(conn_id, None)
        if session is not None:
            with session.lock:
                session.active = False
                session.pending = None

    def set_config(self, conn_id: str, raw: Dict[str, Any]) -> Dict[str, Any]:
        session = self._sessions.get(conn_id)
        if session is None:
            return {}
        updates: Dict[str, Any] = {}
        for key, value in raw.items():
            rule = CONFIG_KEYS.get(key)
            if rule is None:
                continue
            kind = rule[0]
            if kind == "mode" and value in MODE_CODES:
                updates[key] = value
            elif kind == "bool" and isinstance(value, bool):
                updates[key] = value
            elif kind == "float":
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if 0.0 <= number <= 1.0:
                    updates[key] = number
        with session.lock:
            session.config.update(updates)
            return dict(session.config)

    def get_config(self, conn_id: str) -> Dict[str, Any]:
        session = self._sessions.get(conn_id)
        if session is None:
            return {}
        with session.lock:
            return dict(session.config)

    def submit(self, conn_id: str, packet: FramePacket) -> None:
        session = self._sessions.get(conn_id)
        if session is None:
            return
        start_worker = False
        with session.lock:
            if not session.active:
                return
            if session.pending is not None:
                session.dropped += 1
                with self._counters_lock:
                    self._dropped_total += 1
            session.pending = packet
            if not session.running:
                session.running = True
                start_worker = True
        if start_worker:
            try:
                self._executor.submit(self._drain, session)
            except RuntimeError:
                with session.lock:
                    session.running = False

    def stats(self) -> Dict[str, Any]:
        with self._sessions_lock:
            sessions = list(self._sessions.values())
        with self._counters_lock:
            dropped = self._dropped_total
            processed = self._processed_total
        running = 0
        queue_depth = 0
        for session in sessions:
            with session.lock:
                running += int(session.running)
                queue_depth += int(session.pending is not None)
        ocr_stats = getattr(self.analysis, "ocr_stats", None)
        payload = {
            "active_connections": len(sessions),
            "running_workers": running,
            "queue_depth": queue_depth,
            "dropped_frames": dropped,
            "processed_frames": processed,
        }
        if ocr_stats is not None:
            payload["ocr"] = ocr_stats.snapshot()
        return payload

    def _send_threadsafe(self, session: _Session, message: Dict[str, Any]) -> None:
        async def _send() -> None:
            async with session.send_lock:
                if not session.active:
                    return
                try:
                    await session.websocket.send_json(message)
                except Exception:
                    logger.debug("WebSocket 结果回推失败，连接可能已关闭", exc_info=True)

        try:
            asyncio.run_coroutine_threadsafe(_send(), session.loop)
        except RuntimeError:
            pass

    def _drain(self, session: _Session) -> None:
        while True:
            with session.lock:
                packet = session.pending
                session.pending = None
                if packet is None:
                    session.running = False
                    return
            try:
                message = self._process(session, packet)
                with session.lock:
                    should_drop = (not session.active) or (
                        self.settings.ws_stale_result_drop and session.pending is not None
                    )
                    session.processed += 1
                if not should_drop:
                    self._send_threadsafe(session, message)
            except ValueError as exc:
                self._send_threadsafe(
                    session,
                    {
                        "type": "error",
                        "frame_id": packet.frame_id,
                        "code": "bad_image",
                        "detail": str(exc),
                    },
                )
            except Exception as exc:
                logger.exception("WebSocket 帧推理失败: %s", exc)
                self._send_threadsafe(
                    session,
                    {
                        "type": "error",
                        "frame_id": packet.frame_id,
                        "code": "inference_error",
                        "detail": str(exc),
                    },
                )
            finally:
                with self._counters_lock:
                    self._processed_total += 1

    def _process(self, session: _Session, packet: FramePacket) -> Dict[str, Any]:
        started = time.perf_counter()
        image = self.analysis.decode_image(packet.payload)
        decode_ms = (time.perf_counter() - started) * 1000

        with session.lock:
            config = dict(session.config)
        mode = config.get("mode") or MODE_NAMES.get(packet.flags & MODE_MASK, "ocr")
        enable_orientation: Optional[bool] = config.get("enable_orientation")
        if packet.flags & FLAG_ORIENTATION:
            enable_orientation = True
        if packet.flags & FLAG_SKIP_ORIENTATION:
            enable_orientation = False

        if mode == "layout":
            data = self.analysis.layout_array(
                image,
                threshold=config.get("layout_threshold"),
                enable_orientation=enable_orientation,
            )
        elif mode == "ocr":
            ocr_kwargs: Dict[str, Any] = {}
            if "include_regions" in config:
                ocr_kwargs["include_regions"] = config["include_regions"]
            if "layout_threshold" in config:
                ocr_kwargs["layout_threshold"] = config["layout_threshold"]
            data = self.analysis.ocr_array(
                image,
                threshold=config.get("ocr_threshold"),
                enable_orientation=enable_orientation,
                **ocr_kwargs,
            )
        else:
            data = self.analysis.analyze_array(
                image,
                layout_threshold=config.get("layout_threshold"),
                ocr_threshold=config.get("ocr_threshold"),
                return_markdown=bool(config.get("return_markdown", True)),
                enable_orientation=enable_orientation,
            )

        timings = dict(data.get("timings_ms") or {})
        timings = {
            "queue": round((started - packet.recv_perf) * 1000, 2),
            "decode": round(decode_ms, 2),
            **timings,
            "total": round((time.perf_counter() - packet.recv_perf) * 1000, 2),
        }
        data["timings_ms"] = timings
        height, width = image.shape[:2]
        logger.info(
            "WS帧请求完成 conn_id=%s frame_id=%s mode=%s image=%dx%d texts=%d "
            "queue_ms=%.2f decode_ms=%.2f orientation_ms=%.2f layout_ms=%.2f ocr_ms=%.2f total_ms=%.2f",
            session.conn_id,
            packet.frame_id,
            mode,
            width,
            height,
            len(data.get("texts") or []),
            timings.get("queue", 0.0),
            timings.get("decode", 0.0),
            timings.get("orientation_ms", 0.0),
            timings.get("layout_ms", 0.0),
            timings.get("ocr_ms", 0.0),
            timings.get("total", 0.0),
        )
        return {
            "type": "result",
            "frame_id": packet.frame_id,
            "capture_ts_ms": packet.capture_ts_ms,
            "status": "ok",
            "mode": mode,
            "latency_ms": timings,
            "data": data,
            "stats": self.stats(),
        }

    def shutdown(self) -> None:
        with self._sessions_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            with session.lock:
                session.active = False
                session.pending = None
        self._executor.shutdown(wait=False, cancel_futures=True)
