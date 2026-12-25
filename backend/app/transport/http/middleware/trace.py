import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.infra.logger import trace_id_var


class TraceMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming = request.headers.get("X-Trace-Id", "").strip()
        tid = incoming or uuid.uuid4().hex
        token = trace_id_var.set(tid)
        request.state.trace_id = tid
        try:
            response = await call_next(request)
            response.headers["X-Trace-Id"] = tid
            return response
        finally:
            trace_id_var.reset(token)
