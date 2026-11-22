from fastapi import APIRouter, Depends, Request

from app.common.response import Response
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.schemas.chat import ChatAskRequest
from app.services import mcp_agent_service

router = APIRouter(prefix="/chat", tags=["MCP Agent 对话"])


@router.post("/ask")
async def ask(
    body: ChatAskRequest,
    request: Request,
    _current_user: User = Depends(get_current_user),
):
    """登录用户通过自然语言查询自己的预约。"""
    authorization = request.headers.get("Authorization") or ""

    data = await mcp_agent_service.ask(
        question=body.question,
        history=body.history,
        authorization=authorization,
    )

    return Response.success(data=data)
