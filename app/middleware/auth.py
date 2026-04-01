from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings


# 不需要认证的路径
PUBLIC_PATHS = {
    "/api/system/health",
    "/docs",
    "/openapi.json",
    "/redoc",
}


class APIKeyMiddleware(BaseHTTPMiddleware):
    """API Key 认证中间件"""

    async def dispatch(self, request: Request, call_next):
        # 未启用认证，直接放行
        if not settings.auth_enabled:
            return await call_next(request)

        # 公开路径放行
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        # 静态文件和前端资源放行
        if request.url.path.startswith(("/assets/", "/favicon")):
            return await call_next(request)

        # 检查 API Key
        api_key = request.headers.get("X-API-Key")
        if not api_key or api_key not in settings.api_key_list:
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "code": "UNAUTHORIZED",
                        "message": "无效的 API Key",
                        "detail": "请在请求头中提供有效的 X-API-Key",
                    }
                },
            )

        return await call_next(request)
