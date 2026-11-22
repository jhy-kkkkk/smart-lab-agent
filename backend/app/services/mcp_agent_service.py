import logging

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from app.common.exceptions import BusinessException
from app.config import settings
from app.schemas.chat import HistoryMessage

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是智能实验室预约系统的助手，请使用中文简洁回答。

你有一个工具 get_my_reservations，用于查询当前登录用户自己的预约。
工具可传 status：0待审核、1已通过、2已拒绝、3已取消；不传则不按状态筛选。
工具还可传 page 和 page_size，结果可能只是其中一页。

规则：
1. 用户询问自己的预约记录、预约状态或某种状态的预约时，必须调用工具，
   根据本轮工具结果回答，不要只根据历史回答猜测。
2. 用户问“待审核的预约”时，传 status=0；问“已通过”时传 status=1，
   “已拒绝”传 status=2，“已取消”传 status=3。
3. 工具返回错误时说明查询失败，不能说“没有预约”。
4. 工具成功返回空 items 时，才可以说这次查询没有查到记录。
5. 不要编造预约日期、实验室、设备或状态。
6. 你只能查询预约，不能声称已经创建、取消或审核预约。
"""


def _build_model() -> ChatOpenAI:
    if not settings.LLM_API_KEY.strip():
        raise BusinessException(message="未配置 LLM_API_KEY")

    return ChatOpenAI(
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        model=settings.LLM_MODEL,
        temperature=0,
    )


async def _load_mcp_tools(authorization: str):
    """为本次请求创建带 JWT 的 MCP Client，并获取查询工具。"""
    client = MultiServerMCPClient(
        {
            "lab": {
                "transport": "streamable_http",
                "url": (
                    f"http://{settings.MCP_HOST}:"
                    f"{settings.MCP_PORT}{settings.MCP_PATH}"
                ),
                "headers": {"Authorization": authorization},
            }
        }
    )

    try:
        tools = await client.get_tools(server_name="lab")
    except Exception as exc:
        logger.exception("加载 MCP 工具失败")
        raise BusinessException(
            message="加载 MCP 工具失败，请检查 MCP 服务是否运行"
        ) from exc

    # 这一章只让新 Agent 使用“查我的预约”这个只读工具。
    selected = [tool for tool in tools if tool.name == "get_my_reservations"]

    if not selected:
        raise BusinessException(
            message="未找到 get_my_reservations 工具，请检查 MCP 服务"
        )

    return selected


def _build_messages(history: list[HistoryMessage], question: str):
    messages = []

    for item in history:
        if item.role == "user":
            messages.append(HumanMessage(content=item.content))
        else:
            messages.append(AIMessage(content=item.content))

    messages.append(HumanMessage(content=question))
    return messages


def _message_text(message: AIMessage) -> str:
    """读取最终助手回答，兼容字符串或文本块。"""
    if isinstance(message.content, str):
        return message.content.strip()

    if isinstance(message.content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in message.content
        ).strip()

    return ""


async def ask(
    question: str,
    history: list[HistoryMessage],
    authorization: str,
) -> dict:
    model = _build_model()

    # 每次请求分别加载工具：工具里的 Authorization 属于当前用户。
    tools = await _load_mcp_tools(authorization)

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    input_messages = _build_messages(history, question)

    try:
        result = await agent.ainvoke(
            {"messages": input_messages},
            config={
                "recursion_limit": settings.AGENT_RECURSION_LIMIT,
            },
        )
    except GraphRecursionError as exc:
        logger.exception("Agent 达到执行步数上限")
        raise BusinessException(message="处理步骤过多，请缩小问题范围重试") from exc
    except Exception as exc:
        logger.exception("Agent 调用失败")
        raise BusinessException(message="Agent 调用失败，请查看后端日志") from exc

    # 前面是输入的历史与问题；后面才是本轮产生的消息。
    new_messages = result["messages"][len(input_messages) :]

    if not new_messages:
        raise BusinessException(message="助手没有生成回答")

    last_message = new_messages[-1]

    if not isinstance(last_message, AIMessage) or last_message.tool_calls:
        raise BusinessException(message="助手没有生成最终回答")

    answer = _message_text(last_message)

    if not answer:
        raise BusinessException(message="助手回答为空")

    # 统计本轮模型实际提出过哪些工具调用。
    tools_used = list(
        dict.fromkeys(
            call["name"]
            for message in new_messages
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        )
    )

    # 某些工具执行错误会以工具消息返回，不一定抛 Python 异常。
    failed_tools = [
        message
        for message in new_messages
        if isinstance(message, ToolMessage)
        and getattr(message, "status", None) == "error"
    ]

    if failed_tools:
        logger.error("MCP 工具执行失败：%s", failed_tools)
        raise BusinessException(message="查询预约失败，请检查 MCP 服务日志")

    return {
        "answer": answer,
        "tools_used": tools_used,
    }
