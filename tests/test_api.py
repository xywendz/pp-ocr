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
