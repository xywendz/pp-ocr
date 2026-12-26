import asyncio
import json
import os
import threading

os.environ.setdefault("STRICT_MODEL_LOAD", "false")
os.environ.setdefault("LOG_LEVEL", "warning")

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app
from app.services.frame_pipeline import (
    FLAG_JPEG,
    FLAG_ORIENTATION,
    FLAG_SKIP_ORIENTATION,
    HEADER,
    MAGIC,
    MODE_ANALYZE,
    MODE_OCR,
    VERSION,
    FramePipeline,
    pack_frame,
    parse_frame,
)

JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


class ImmediateStub:
    def __init__(self):
        self.calls = []

    def decode_image(self, payload):
        assert payload == JPEG
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def ocr_array(self, image, threshold=None, enable_orientation=None):
        self.calls.append(("ocr", threshold, enable_orientation))
        return {
            "texts": [{"id": "t1", "text": "hello", "score": 0.9, "bbox": [0, 0, 1, 1], "polygon": []}],
            "timings_ms": {"orientation_ms": 1.0, "ocr_ms": 2.0},
        }

    def layout_array(self, image, threshold=None, enable_orientation=None):
        self.calls.append(("layout", threshold, enable_orientation))
        return {"regions": [], "timings_ms": {"orientation_ms": 1.0, "layout_ms": 2.0}}

    def analyze_array(self, image, **kwargs):
        self.calls.append(("analyze", kwargs))
        return {
            "texts": [],
            "regions": [],
            "layout_markdown": "hello",
            "timings_ms": {"orientation_ms": 1.0, "layout_ms": 2.0, "ocr_ms": 3.0},
        }


class BlockingStub(ImmediateStub):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def ocr_array(self, image, threshold=None, enable_orientation=None):
        self.started.set()
        assert self.release.wait(timeout=5), "worker 未被释放"
        return super().ocr_array(image, threshold=threshold, enable_orientation=enable_orientation)


class StubWebSocket:
    def __init__(self, loop):
        self.loop = loop
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)


def test_header_layout():
    assert HEADER.size == 32


def test_pack_parse_roundtrip():
    frame = pack_frame(JPEG, frame_id=42, capture_ts_ms=1766730000000, quality_score=350, mode="analyze", orientation=True)
    assert len(frame) == HEADER.size + len(JPEG)
    packet = parse_frame(frame, max_bytes=1024)
    assert packet.frame_id == 42
    assert packet.capture_ts_ms == 1766730000000
    assert packet.quality_score == 350
    assert packet.payload == JPEG
    assert packet.flags == FLAG_JPEG | MODE_ANALYZE | FLAG_ORIENTATION
    skipped = pack_frame(JPEG, 43, 2, mode="ocr", skip_orientation=True)
    assert parse_frame(skipped, 1024).flags == FLAG_JPEG | MODE_OCR | FLAG_SKIP_ORIENTATION


@pytest.mark.parametrize(
    "frame",
    [
        b"short",
        b"XX" + pack_frame(JPEG, 1, 1)[2:],
        HEADER.pack(b"PO", 99, FLAG_JPEG | MODE_OCR, 1, 1, 0, len(JPEG), b"\x00" * 6) + JPEG,
        HEADER.pack(MAGIC, VERSION, 0, 1, 1, 0, len(JPEG), b"\x00" * 6) + JPEG,
        HEADER.pack(MAGIC, VERSION, FLAG_JPEG | MODE_OCR, 1, 1, 0, len(JPEG) + 1, b"\x00" * 6) + JPEG,
        HEADER.pack(MAGIC, VERSION, FLAG_JPEG | MODE_OCR, 1, 1, 0, 3, b"\x00" * 6) + b"abc",
    ],
)
def test_parse_frame_rejects_invalid(frame):
    with pytest.raises(ValueError):
        parse_frame(frame, max_bytes=1024)


def test_parse_frame_size_limit():
    frame = pack_frame(JPEG, 1, 1)
    with pytest.raises(ValueError, match="超出限制"):
        parse_frame(frame, max_bytes=len(JPEG) - 1)


def test_latest_wins_and_stale_result_suppression():
    async def scenario():
        stub = BlockingStub()
        pipeline = FramePipeline(Settings(ws_workers=1, ws_stale_result_drop=True), stub)
        ws = StubWebSocket(asyncio.get_running_loop())
        conn_id = pipeline.register(ws)

        pipeline.submit(conn_id, parse_frame(pack_frame(JPEG, 1, 1000, mode="ocr"), 1024))
        assert stub.started.wait(timeout=3)
        pipeline.submit(conn_id, parse_frame(pack_frame(JPEG, 2, 1001, mode="ocr"), 1024))
        pipeline.submit(conn_id, parse_frame(pack_frame(JPEG, 3, 1002, mode="ocr"), 1024))

        assert pipeline.stats()["dropped_frames"] == 1
        assert pipeline.stats()["queue_depth"] == 1

        stub.release.set()
        for _ in range(40):
            await asyncio.sleep(0.02)
            if len(stub.calls) >= 2 and len(ws.sent) >= 1:
                break

        assert len(stub.calls) == 2
        results = [item for item in ws.sent if item.get("type") == "result"]
        assert len(results) == 1
        assert results[0]["frame_id"] == 3
        assert results[0]["latency_ms"]["total"] >= 0
        pipeline.unregister(conn_id)
        pipeline.shutdown()

    asyncio.run(scenario())


def test_websocket_handshake_config_and_bad_frame():
    with TestClient(app) as client:
        with client.websocket_connect("/v1/stream/ocr") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello["protocol_version"] == 1
            assert hello["max_frame_bytes"] == get_settings().ws_max_frame_bytes

            ws.send_text(json.dumps({"type": "config", "config": {"mode": "ocr", "enable_orientation": False}}))
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["config"]["mode"] == "ocr"
            assert ack["config"]["enable_orientation"] is False

            ws.send_bytes(b"not-a-frame")
            error = ws.receive_json()
            assert error["type"] == "error"
            assert error["code"] == "bad_frame"


def test_websocket_end_to_end_result():
    stub = ImmediateStub()
    pipeline = FramePipeline(get_settings(), stub)
    try:
        with TestClient(app) as client:
            client.app.state.frame_pipeline = pipeline
            with client.websocket_connect("/v1/stream/ocr") as ws:
                assert ws.receive_json()["type"] == "hello"
                ws.send_bytes(pack_frame(JPEG, 7, 1766730000000, 300, mode="ocr"))
                message = ws.receive_json()
                assert message["type"] == "result"
                assert message["frame_id"] == 7
                assert message["capture_ts_ms"] == 1766730000000
                assert message["status"] == "ok"
                assert message["mode"] == "ocr"
                assert message["data"]["texts"][0]["text"] == "hello"
                assert "queue" in message["latency_ms"]
                assert "decode" in message["latency_ms"]
                assert "total" in message["latency_ms"]
                assert stub.calls == [("ocr", None, None)]
            assert pipeline.stats()["active_connections"] == 0
    finally:
        pipeline.shutdown()


def test_ws_orientation_override_precedence():
    stub = ImmediateStub()
    pipeline = FramePipeline(get_settings(), stub)
    try:
        with TestClient(app) as client:
            client.app.state.frame_pipeline = pipeline
            with client.websocket_connect("/v1/stream/ocr") as ws:
                assert ws.receive_json()["type"] == "hello"

                ws.send_bytes(pack_frame(JPEG, 11, 1, mode="ocr", skip_orientation=True))
                assert ws.receive_json()["frame_id"] == 11
                assert stub.calls[-1] == ("ocr", None, False)

                ws.send_text(json.dumps({"type": "config", "config": {"enable_orientation": False}}))
                assert ws.receive_json()["type"] == "config_ack"
                ws.send_bytes(pack_frame(JPEG, 12, 2, mode="ocr"))
                assert ws.receive_json()["frame_id"] == 12
                assert stub.calls[-1] == ("ocr", None, False)

                ws.send_bytes(pack_frame(JPEG, 13, 3, mode="ocr", orientation=True))
                assert ws.receive_json()["frame_id"] == 13
                assert stub.calls[-1] == ("ocr", None, True)

                ws.send_bytes(pack_frame(JPEG, 14, 4, mode="ocr", orientation=True, skip_orientation=True))
                assert ws.receive_json()["frame_id"] == 14
                assert stub.calls[-1] == ("ocr", None, False)
    finally:
        pipeline.shutdown()
