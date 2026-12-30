from __future__ import annotations

import hmac
from typing import Optional

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse

AUTH_HEADER = "Authorization"
ALT_AUTH_HEADER = "X-Auth-Token"
WS_TOKEN_QUERY = "token"
UNAUTHORIZED_DETAIL = "未授权：缺少或无效的 Auth Token"
# 公开只读监控接口，设置 AUTH_TOKEN 时也无需鉴权
PUBLIC_API_PATHS = frozenset({"/v1/stats"})


def token_from_headers(headers) -> Optional[str]:
    """支持 Authorization: Bearer <token> 与 X-Auth-Token: <token>。"""
    authorization = headers.get(AUTH_HEADER)
    if authorization:
        scheme, _, credential = authorization.partition(" ")
        if scheme.lower() == "bearer" and credential.strip():
            return credential.strip()
    alt = headers.get(ALT_AUTH_HEADER)
    if alt and alt.strip():
        return alt.strip()
    return None


def is_authorized(token: Optional[str], expected: str) -> bool:
    expected = (expected or "").strip()
    if not expected:
        return True
    return bool(token) and hmac.compare_digest(token.strip(), expected)


def unauthorized_response() -> JSONResponse:
    return JSONResponse(
        status_code=401,
        content={"detail": UNAUTHORIZED_DETAIL},
        headers={"WWW-Authenticate": "Bearer"},
    )


def http_auth_required(request: Request, expected: str) -> bool:
    return is_authorized(token_from_headers(request.headers), expected)


def ws_auth_required(websocket: WebSocket, expected: str) -> bool:
    # 浏览器 WebSocket 不能自定义请求头，额外支持 ?token= 查询参数
    token = websocket.query_params.get(WS_TOKEN_QUERY) or token_from_headers(websocket.headers)
    return is_authorized(token, expected)
