import json
import logging

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.common.exceptions import BusinessException
from app.config import settings

logger = logging.getLogger(__name__)


async def call_get_my_reservations(
    authorization: str,
    status: int | None = None,
    page: int = 1,
    page_size: int = 10,
) -> dict:
    """从 FastAPI 调用 MCP 的“查询我的预约”工具。"""

    if not authorization:
        raise BusinessException(message="缺少登录凭证", code=401)

    # "lab" 是客户端内部的连接名，不要求与 FastMCP("lab-agent") 同名。
    client = MultiServerMCPClient(
        {
            "lab": {
                "transport": "streamable_http",
                "url": (
                    f"http://{settings.MCP_HOST}:"
                    f"{settings.MCP_PORT}{settings.MCP_PATH}"
                ),
                "headers": {
                    "Authorization": authorization,
                },
            }
        }
    )

    try:
        # 先从 MCP Server 获取工具定义。
        tools = await client.get_tools(server_name="lab")

        # 找到你上一节注册的工具。
        tool = next(
            (item for item in tools if item.name == "get_my_reservations"),
            None,
        )
        if tool is None:
            raise BusinessException(message="MCP 服务中未找到 get_my_reservations 工具")

        # 只传筛选条件；用户身份由 MCP Server 从 Token 获取。
        payload = {
            "page": page,
            "page_size": page_size,
        }
        if status is not None:
            payload["status"] = status

        result = await tool.ainvoke(payload)

        # 不同版本的适配器可能返回文本，或文本块列表。
        # 统一提取其中的 JSON 文本。
        content = getattr(result, "content", result)

        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = next(
                (
                    block.get("text")
                    for block in content
                    if isinstance(block, dict) and isinstance(block.get("text"), str)
                ),
                None,
            )
        else:
            text = None

        if not text:
            raise BusinessException(message="MCP 工具没有返回可解析的内容")

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise BusinessException(message="MCP 工具返回的不是 JSON") from exc

        if not isinstance(data, dict):
            raise BusinessException(message="MCP 工具返回格式错误")

        # 你上一节的工具用 ok 表示业务查询是否成功。
        if data.get("ok") is not True:
            raise BusinessException(message=data.get("error") or "查询我的预约失败")

        return data

    except BusinessException:
        raise
    except Exception as exc:
        logger.exception("调用 MCP get_my_reservations 失败")
        raise BusinessException(
            message="MCP 服务不可用，请确认 8001 端口的服务已启动"
        ) from exc
