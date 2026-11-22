"""实验室系统 MCP Server。

在 backend 目录运行：
    python mcp_server.py
"""

import logging

from fastmcp import FastMCP

from fastmcp.server.dependencies import get_http_request

from app.common.exceptions import BusinessException
from app.config import settings
from app.database import SessionLocal
from app.dependencies.mcp_auth import get_user_from_authorization
from app.services import reservation_service

logger = logging.getLogger(__name__)

mcp = FastMCP("lab-agent")


@mcp.tool()
def get_my_reservations(
    status: int | None = None,
    page: int = 1,
    page_size: int = 10,
) -> dict:
    """查询当前登录用户自己的预约记录。

    status 可选：0待审核、1已通过、2已拒绝、3已取消。
    page 从 1 开始；page_size 为 1 到 50。
    """

    try:
        authorization = get_http_request().headers.get("authorization")

        with SessionLocal() as db:
            current_user = get_user_from_authorization(
                db,
                authorization,
            )

            result = reservation_service.get_my_reservations_as_dict(
                db=db,
                current_user=current_user,
                status=status,
                page=page,
                page_size=page_size,
            )

            return {
                "ok": True,
                **result,
            }

    except BusinessException as exc:
        return {
            "ok": False,
            "error": exc.message,
            "items": [],
            "count": 0,
        }

    except Exception:
        logger.exception("get_my_reservations 查询失败")
        return {
            "ok": False,
            "error": "查询预约失败，请稍后重试",
            "items": [],
            "count": 0,
        }


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host=settings.MCP_HOST,
        port=settings.MCP_PORT,
        path=settings.MCP_PATH,
        uvicorn_config={"ws": "websockets"},
    )
