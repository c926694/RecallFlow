from typing import Any, Generic, TypeVar

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.infra.logger import logger

T = TypeVar("T")

CODE_OK = 0
CODE_INVALID_PARAMS = 10001
CODE_UNAUTHORIZED = 10002
CODE_FORBIDDEN = 10003
CODE_NOT_FOUND = 10004
CODE_TOO_MANY_REQ = 10005
CODE_CONFLICT = 10009
CODE_INTERNAL_ERROR = 10500

# 20xxx: user 模块错误码
CODE_USER_INVALID_CREDENTIALS = 20001
CODE_USER_ALREADY_EXISTS = 20002
CODE_USER_EMPTY_CREDENTIALS = 20003

# 30xxx: knowledge 与 wiki 模块错误码
CODE_KB_NOT_FOUND = 30001
CODE_DOC_NOT_FOUND = 30002
CODE_DOC_CONFLICT = 30003
CODE_DOC_TOO_LARGE = 30004
CODE_DOC_UNSUPPORTED = 30005
CODE_WIKI_VERSION_CONFLICT = 30101
CODE_WIKI_SLUG_CONFLICT = 30102

# 40xxx: chat、hitl、memory、eval 模块错误码
CODE_SESSION_NOT_FOUND = 40001
CODE_APPROVAL_NOT_FOUND = 40002
CODE_APPROVAL_RESOLVED = 40003
CODE_MEMORY_INVALID = 40004
CODE_EVAL_NOT_FOUND = 40005
CODE_COLLAB_INACTIVE = 40006

DEFAULT_MESSAGES: dict[int, str] = {
    CODE_OK: "ok",
    CODE_INVALID_PARAMS: "请求参数不合法",
    CODE_UNAUTHORIZED: "未登录或登录状态已失效",
    CODE_FORBIDDEN: "没有权限执行该操作",
    CODE_NOT_FOUND: "资源或接口不存在",
    CODE_TOO_MANY_REQ: "请求过于频繁，请稍后再试",
    CODE_CONFLICT: "资源状态冲突",
    CODE_INTERNAL_ERROR: "服务内部错误",
    CODE_USER_INVALID_CREDENTIALS: "账号或密码错误",
    CODE_USER_ALREADY_EXISTS: "该账号已存在",
    CODE_USER_EMPTY_CREDENTIALS: "账号和密码不能为空",
    CODE_KB_NOT_FOUND: "知识库不存在",
    CODE_DOC_NOT_FOUND: "文档不存在",
    CODE_DOC_CONFLICT: "文档已存在，请启用覆盖重传",
    CODE_DOC_TOO_LARGE: "上传文件超过 32 MiB 上限",
    CODE_DOC_UNSUPPORTED: "不支持该文件类型",
    CODE_WIKI_VERSION_CONFLICT: "页面已被他人更新，请刷新最新内容后合并保存",
    CODE_WIKI_SLUG_CONFLICT: "页面标识已存在，请使用其他标识",
    CODE_SESSION_NOT_FOUND: "会话不存在",
    CODE_APPROVAL_NOT_FOUND: "审批单不存在",
    CODE_APPROVAL_RESOLVED: "该审批单已处理或已失效",
    CODE_MEMORY_INVALID: "记忆参数无效",
    CODE_EVAL_NOT_FOUND: "评测数据集或运行记录不存在",
    CODE_COLLAB_INACTIVE: "当前子任务未在运行",
}


class Response(BaseModel, Generic[T]):
    code: int = CODE_OK
    data: T | None = None
    msg: str = "ok"


class BizError(Exception):
    def __init__(self, code: int, msg: str = "", data: Any = None) -> None:
        self.code = code
        self.msg = msg or DEFAULT_MESSAGES.get(code, "请求处理失败")
        self.data = data
        super().__init__(self.msg)


def ok(data: T | None = None) -> Response[T]:
    return Response(code=CODE_OK, data=data, msg="ok")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(BizError)
    async def handle_biz_error(request: Request, exc: BizError) -> JSONResponse:
        request.state.biz_code = exc.code
        payload = Response(code=exc.code, data=exc.data, msg=exc.msg).model_dump(mode="json")
        return JSONResponse(status_code=200, content=payload)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        request.state.biz_code = CODE_INVALID_PARAMS
        payload = Response(
            code=CODE_INVALID_PARAMS,
            data=None,
            msg=DEFAULT_MESSAGES[CODE_INVALID_PARAMS],
        ).model_dump(mode="json")
        return JSONResponse(status_code=200, content=payload)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request.state.biz_code = CODE_INTERNAL_ERROR
        logger.exception("服务内部错误: %s", request.url.path)
        payload = Response(
            code=CODE_INTERNAL_ERROR,
            data=None,
            msg=DEFAULT_MESSAGES[CODE_INTERNAL_ERROR],
        ).model_dump(mode="json")
        return JSONResponse(status_code=200, content=payload)
