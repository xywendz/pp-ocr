import os

os.environ.setdefault("STRICT_MODEL_LOAD", "false")
os.environ.setdefault("LOG_LEVEL", "warning")

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import main
from app.config import Settings

TOKEN = "s3cret-token"


@pytest.fixture
def secured_client(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: Settings(auth_token=TOKEN, strict_model_load=False, log_level="warning"),
    )
    with TestClient(main.app) as client:
        yield client


def test_auth_disabled_by_default():
    with TestClient(main.app) as client:
        # 未配置 AUTH_TOKEN 时接口保持开放（缺少 file 返回 422 而非 401）
        for path in ("/v1/analyze", "/v1/layout", "/v1/ocr"):
            assert client.post(path).status_code == 422


@pytest.mark.parametrize("path", ["/v1/analyze", "/v1/layout", "/v1/ocr"])
def test_http_requires_valid_token(secured_client, path):
    missing = secured_client.post(path)
    assert missing.status_code == 401
    assert "Auth Token" in missing.json()["detail"]
    assert missing.headers["www-authenticate"] == "Bearer"

    assert secured_client.post(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert secured_client.post(path, headers={"X-Auth-Token": "wrong"}).status_code == 401
    assert secured_client.post(path, headers={"Authorization": "Basic " + TOKEN}).status_code == 401

    assert secured_client.post(path, headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 422
    assert secured_client.post(path, headers={"Authorization": f"bearer {TOKEN}"}).status_code == 422
    assert secured_client.post(path, headers={"X-Auth-Token": TOKEN}).status_code == 422


def test_public_paths_remain_accessible(secured_client):
    assert secured_client.get("/").status_code == 200
    assert secured_client.get("/stream").status_code == 200
    assert secured_client.get("/static/auth.js").status_code == 200
    assert secured_client.get("/health").status_code == 200
    assert secured_client.get("/openapi.json").status_code == 200
    # /ready 在无模型时为 503，但不应被鉴权拦截为 401
    assert secured_client.get("/ready").status_code != 401
    # /v1/stats 为公开只读监控接口
    assert secured_client.get("/v1/stats").status_code == 200
    assert secured_client.get("/v1/stats/").status_code == 200
    assert secured_client.get("/v1/stats", headers={"Authorization": "Bearer wrong"}).status_code == 200


def test_cors_preflight_not_blocked(secured_client):
    response = secured_client.options(
        "/v1/analyze",
        headers={
            "Origin": "http://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Authorization",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"


def test_websocket_requires_valid_token(secured_client):
    with pytest.raises(WebSocketDisconnect):
        with secured_client.websocket_connect("/v1/stream/ocr"):
            pass

    with pytest.raises(WebSocketDisconnect):
        with secured_client.websocket_connect("/v1/stream/ocr?token=wrong"):
            pass

    with secured_client.websocket_connect(f"/v1/stream/ocr?token={TOKEN}") as ws:
        assert ws.receive_json()["type"] == "hello"

    with secured_client.websocket_connect(
        "/v1/stream/ocr", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as ws:
        assert ws.receive_json()["type"] == "hello"


def test_pages_expose_token_ui_and_localstorage(secured_client):
    for path in ("/", "/stream"):
        html = secured_client.get(path).text
        assert 'id="tokenSettingsBtn"' in html
        assert 'id="tokenPanel"' in html
        assert 'id="authToken"' in html
        assert 'id="saveTokenBtn"' in html
        assert 'id="clearTokenBtn"' in html
        assert "/static/auth.js" in html
        assert 'class="topbar-tools"' in html
        assert "topbar-right" not in html

    root_html = secured_client.get("/").text
    assert 'id="modelStatus"' in root_html
    assert 'href="/stream" class="nav-link"' in root_html
    assert "实时关键帧识别" in root_html

    stream_html = secured_client.get("/stream").text
    assert 'href="/" class="nav-link"' in stream_html

    auth_js = secured_client.get("/static/auth.js").text
    assert "localStorage" in auth_js
    assert "pp_ocr_auth_token" in auth_js
    assert "Authorization" in auth_js
    assert "auth-token-changed" in auth_js
    assert "tokenSettingsBtn" in auth_js
    assert "tokenPanel" in auth_js
