from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=50)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=20000)
    contract_type: Literal["internal", "external", "all"] = "all"
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question 不能为空或仅含空白字符")
        return value


class ReviewRequest(BaseModel):
    contract_text: str = Field(min_length=1, max_length=50000)
    contract_type: Literal["auto", "internal", "external"] = "auto"

    @field_validator("contract_text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("contract_text 不能为空或仅含空白字符")
        return value


class FollowupRequest(BaseModel):
    """追问请求：带上一份已完成的审查结果，不重传合同原文。"""

    question: str = Field(min_length=1, max_length=1000)
    report: dict[str, Any]
    # 之前几轮的问答，用于"你刚才说的那一点"这类引用上一轮的追问。
    # 不在这里限制长度：客户端可能仍发送完整历史，超长由下面的清洗截取，
    # 直接 422 会让长对话从某一轮起再也无法继续。
    history: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question 不能为空或仅含空白字符")
        return value

    @field_validator("history")
    @classmethod
    def _clean_history(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = str(item.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                cleaned.append({"role": role, "content": content[:500]})
        return cleaned[-6:]

    @field_validator("report")
    @classmethod
    def _report_has_clauses(cls, value: dict[str, Any]) -> dict[str, Any]:
        clauses = value.get("clauses")
        if not isinstance(clauses, list) or not clauses:
            raise ValueError("report.clauses 必须是非空数组")
        # 服务端主动丢弃条款原文：客户端即使照抄整份报告，原文也不会进入追问流程，
        # 更不会到模型提示词里。只保留追问需要的结构化字段。
        value = dict(value)
        value["clauses"] = [
            {key: item for key, item in clause.items() if key != "text"}
            for clause in clauses
            if isinstance(clause, dict)
        ]
        return value
