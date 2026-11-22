from typing import Literal

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    """之前的一条用户消息或助手回答"""

    role: Literal["user", "assistant"]
    content: str


class ChatAskRequest(BaseModel):
    """本次提问"""

    question: str = Field(min_length=1, description="本次问题")
    history: list[HistoryMessage] = Field(default_factory=list)
