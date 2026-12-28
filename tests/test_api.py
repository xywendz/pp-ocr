import os

os.environ.setdefault("STRICT_MODEL_LOAD", "false")
os.environ.setdefault("LOG_LEVEL", "warning")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


def test_root_page():
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "图文识别工作台" in response.text


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert isinstance(response.json()["ready"], bool)


def test_stream_page_has_frame_list():
    with TestClient(app) as client:
        response = client.get("/stream")
    assert response.status_code == 200
    assert "上传关键帧" in response.text
    assert 'id="frameStrip"' in response.text
    assert "openLightbox" in response.text
    assert "上传当前帧" in response.text
    assert "lastSendAt" not in response.text


def test_openapi_schema():
    with TestClient(app) as client:
        response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/v1/analyze" in response.json()["paths"]


def test_enable_orientation_parameter(monkeypatch):
    import cv2
    import numpy as np
    from app.services.layout_service import LayoutService
    from app.services.ocr_service import OCRService
    from app.services.orientation_service import OrientationService

    calls = {"detect": 0}

    def fake_detect(self, image):
        calls["detect"] += 1
        return {"detected_angle": 0, "score": 0.99, "scores": [0.99, 0.01, 0.0, 0.0]}

    monkeypatch.setattr(OrientationService, "detect", fake_detect)
    monkeypatch.setattr(LayoutService, "detect", lambda self, image, *a, **k: [])
    monkeypatch.setattr(OCRService, "recognize", lambda self, image, *a, **k: [])

    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", image)
    files = {"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")}

    with TestClient(app) as client:
        calls["detect"] = 0  # 排除启动预热时的那次检测
        disabled = client.post("/v1/analyze", files=files, data={"enable_orientation": "false"})
        assert disabled.status_code == 200
        assert disabled.json()["orientation"]["correction"] == "disabled"
        assert calls["detect"] == 0

        enabled = client.post("/v1/ocr", files=files, data={"enable_orientation": "true"})
        assert enabled.status_code == 200
        assert enabled.json()["orientation"]["correction"] == "none"
        assert calls["detect"] == 1

        disabled_layout = client.post("/v1/layout", files=files, data={"enable_orientation": "false"})
        assert disabled_layout.status_code == 200
        assert disabled_layout.json()["orientation"]["correction"] == "disabled"
        assert calls["detect"] == 1


def test_ocr_output_is_formatted(monkeypatch):
    import cv2
    import numpy as np
    from app.services.layout_service import LayoutService
    from app.services.ocr_service import OCRService

    detections = [
        {
            "text": "  中 文 \n 测 试 ",
            "score": 0.99,
            "bbox": [10, 10, 90, 40],
            "polygon": [[10, 10], [90, 10], [90, 40], [10, 40]],
        },
        {
            "text": "Hello   World",
            "score": 0.99,
            "bbox": [100, 10, 200, 40],
            "polygon": [[100, 10], [200, 10], [200, 40], [100, 40]],
        },
        {
            "text": "完成。\n下一行",
            "score": 0.99,
            "bbox": [10, 60, 90, 100],
            "polygon": [[10, 60], [90, 60], [90, 100], [10, 100]],
        },
    ]
    monkeypatch.setattr(LayoutService, "detect", lambda self, image, *a, **k: [])
    monkeypatch.setattr(OCRService, "recognize", lambda self, image, *a, **k: detections)

    image = np.full((120, 320, 3), 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", image)
    files = {"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")}

    with TestClient(app) as client:
        ocr = client.post("/v1/ocr", files=files, data={"enable_orientation": "false"})
        assert ocr.status_code == 200
        assert [item["text"] for item in ocr.json()["texts"]] == [
            "中文测试",
            "Hello World",
            "完成。\n下一行",
        ]

        analyze = client.post("/v1/analyze", files=files, data={"enable_orientation": "false"})
        assert analyze.status_code == 200
        assert analyze.json()["layout_markdown"] == "中文测试Hello World\n完成。\n下一行"


def test_ocr_timing_stats_and_request_log(monkeypatch, caplog):
    import logging

    import cv2
    import numpy as np
    from app.services.ocr_service import OCRService

    monkeypatch.setattr(OCRService, "recognize", lambda self, image, *a, **k: [])

    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", image)
    files = {"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")}

    with TestClient(app) as client:
        before = client.get("/v1/stats").json()["ocr"]["count"]
        with caplog.at_level(logging.INFO, logger="app.services.analysis_service"):
            response = client.post("/v1/ocr", files=files, data={"enable_orientation": "false"})
        assert response.status_code == 200
        timings = response.json()["timings_ms"]
        assert "ocr_ms" in timings
        assert "total_ms" in timings

        stats = client.get("/v1/stats").json()["ocr"]
        assert stats["count"] == before + 1
        assert stats["last_ms"] >= 0
        assert stats["min_ms"] <= stats["avg_ms"] <= stats["max_ms"]
        assert any("OCR请求完成" in record.getMessage() for record in caplog.records)


def test_ocr_returns_image_regions_by_default(monkeypatch):
    import cv2
    import numpy as np
    from app.services.layout_service import LayoutService
    from app.services.ocr_service import OCRService

    calls = {"detect": 0, "allowed": None}

    def fake_detect(self, image, threshold=0.5, allowed_types=None):
        calls["detect"] += 1
        calls["allowed"] = allowed_types
        return [{"type": "image", "score": 0.9, "bbox": [10, 20, 110, 120]}]

    monkeypatch.setattr(LayoutService, "detect", fake_detect)
    monkeypatch.setattr(OCRService, "recognize", lambda self, image, *a, **k: [])

    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", image)
    files = {"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")}

    with TestClient(app) as client:
        calls["detect"] = 0
        response = client.post("/v1/ocr", files=files, data={"enable_orientation": "false"})
        assert response.status_code == 200
        body = response.json()
        assert body["regions"] == [
            {"id": "r1", "type": "image", "bbox": [10.0, 20.0, 110.0, 120.0], "score": 0.9}
        ]
        assert "layout_ms" in body["timings_ms"]
        assert calls["detect"] == 1
        assert calls["allowed"] == ["image", "chart", "header_image", "footer_image"]

        calls["detect"] = 0
        skipped = client.post(
            "/v1/ocr",
            files=files,
            data={"enable_orientation": "false", "include_regions": "false"},
        )
        assert skipped.status_code == 200
        assert skipped.json()["regions"] == []
        assert "layout_ms" not in skipped.json()["timings_ms"]
        assert calls["detect"] == 0

        calls["detect"] = 0
        custom = client.post(
            "/v1/ocr",
            files=files,
            data={"enable_orientation": "false", "region_types": "chart,table"},
        )
        assert custom.status_code == 200
        assert calls["allowed"] == ["chart", "table"]
