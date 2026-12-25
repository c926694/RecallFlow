from fastapi import APIRouter

from app.modules.knowledge.kb_router import router as kb_router
from app.modules.knowledge.wiki_router import router as wiki_router

router = APIRouter()
router.include_router(kb_router)
router.include_router(wiki_router)
