from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from app.common.response import Response
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.services import mcp_client_service

router = APIRouter(prefix="/mcp", tags=["MCP 服务调试"])


@router.get("/my-reservations")
async def get_my_reservations_by_mcp(
    request: Request,
    _current_user: Annotated[User, Depends(get_current_user)],
    status: Annotated[int | None, Query(ge=0, le=3)] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=50)] = 10,
):
    """通过 MCP 查询当前登录用户的预约。"""

    authorization = request.headers.get("authorization") or ""

    data = await mcp_client_service.call_get_my_reservations(
        authorization=authorization,
        status=status,
        page=page,
        page_size=page_size,
    )
    return Response.success(data=data)
