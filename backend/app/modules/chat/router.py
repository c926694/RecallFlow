from fastapi import APIRouter

from app.modules.chat.approval_router import router as approval_router
from app.modules.chat.chat_router import router as chat_router
from app.modules.chat.extension_router import router as extension_router
from app.modules.chat.memory_router import router as memory_router

router = APIRouter()
router.include_router(chat_router)
router.include_router(approval_router)
router.include_router(memory_router)
router.include_router(extension_router)
