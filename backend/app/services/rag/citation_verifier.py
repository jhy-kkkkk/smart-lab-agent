"""强制条款引用协议与确定性引用核验器（Citation Verifier）。

解决的核心问题：
1. 防止 LLM 回答规章/SOP 问题时不标出处，无法溯源；
2. 防止 LLM 编造不存在的条款号（如凭空写出 [实验室安全管理总则 §9.9]）；
3. 当检索触发超纲拒答（abstained=True）时，确保回答明确拒答且不附带虚假条款引用。
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

# 匹配 [文档名 §1.2] 或 [文档名 §1.2.3]
_BRACKET_CITATION_RE = re.compile(r"\[([^\[\]\n]+?)\s*(§\d+(?:\.\d+)*)\]")
# 匹配独立的条款号引用，如 §1.2
_BARE_CLAUSE_RE = re.compile(r"§\d+(?:\.\d+)*")

ABSTAIN_KEYWORDS = (
    "未收录",
    "未找到",
    "没有相关",
    "超出",
    "知识库中暂无",
    "无法确认",
    "暂未覆盖",
    "无法提供",
    "请联系实验室管理员",
)


class ParentEvidence(BaseModel):
    parent_id: str
    doc_title: str
    source_file: str
    clause_id: str
    section_path: str
    citation_tag: str
    score: float
    dense_score: float
    lexical_bonus: float
    matched_children: int = 1
    content: str


class RAGSearchResult(BaseModel):
    query: str
    abstained: bool = False
    abstain_reason: str | None = None
    abstain_message: str | None = None
    top_score: float = 0.0
    top_dense_score: float = 0.0
    evidence: list[ParentEvidence] = Field(default_factory=list)
    allowed_citations: list[str] = Field(default_factory=list)
    formatted_context: str = ""


class CitationVerificationResult(BaseModel):
    passed: bool
    abstained: bool
    found_citations: list[str] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    missing_citation: bool = False
    abstain_violation: bool = False
    reason: str = "ok"


def _normalize_tag(doc_title: str, clause_id: str) -> str:
    return f"[{doc_title.strip()} {clause_id.strip()}]"


def verify_citations(
    answer: str,
    allowed_citations: list[str],
    abstained: bool = False,
) -> CitationVerificationResult:
    """确定性校验回答中的条款引用是否全部真实合法。"""
    text = (answer or "").strip()
    bracket_matches = _BRACKET_CITATION_RE.findall(text)
    found_tags = [_normalize_tag(doc, clause) for doc, clause in bracket_matches]
    bare_clauses = _BARE_CLAUSE_RE.findall(text)

    if abstained:
        has_abstain_phrase = any(kw in text for kw in ABSTAIN_KEYWORDS)
        has_fake_clause = bool(found_tags or bare_clauses)
        if not has_abstain_phrase or has_fake_clause:
            reason_parts = []
            if not has_abstain_phrase:
                reason_parts.append("超纲问题未明确拒答")
            if has_fake_clause:
                reason_parts.append(f"超纲拒答场景下禁止引用条款：{found_tags or bare_clauses}")
            return CitationVerificationResult(
                passed=False,
                abstained=True,
                found_citations=found_tags,
                invalid_citations=found_tags or bare_clauses,
                abstain_violation=True,
                reason="；".join(reason_parts),
            )
        return CitationVerificationResult(
            passed=True,
            abstained=True,
            reason="ok_abstained",
        )

    # 非拒答场景：构建白名单（精确标签 + 允许的条款号集合）
    allowed_set = set(allowed_citations)
    allowed_clauses = set()
    for tag in allowed_citations:
        m = _BARE_CLAUSE_RE.search(tag)
        if m:
            allowed_clauses.add(m.group(0))

    valid_citations: list[str] = []
    invalid_citations: list[str] = []

    for tag in found_tags:
        if tag in allowed_set:
            if tag not in valid_citations:
                valid_citations.append(tag)
        else:
            invalid_citations.append(tag)

    # 检查是否存在脱离方括号的非法裸条款号（如文内胡编 §9.9）
    for clause in bare_clauses:
        if clause not in allowed_clauses and clause not in invalid_citations:
            invalid_citations.append(clause)

    if invalid_citations:
        return CitationVerificationResult(
            passed=False,
            abstained=False,
            found_citations=found_tags,
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            reason=f"检测到未在召回证据中出现的伪造/非法条款引用：{invalid_citations}",
        )

    if not valid_citations:
        return CitationVerificationResult(
            passed=False,
            abstained=False,
            found_citations=found_tags,
            missing_citation=True,
            reason="回答未包含强制标准条款引用（格式：[文档名 §条款号]）",
        )

    return CitationVerificationResult(
        passed=True,
        abstained=False,
        found_citations=found_tags,
        valid_citations=valid_citations,
        reason="ok",
    )


def enforce_citations(
    answer: str,
    rag_result: RAGSearchResult,
) -> tuple[str, CitationVerificationResult]:
    """后置强制守护：
    - 若超纲拒答：强制返回标准化拒答文案，杜绝幻觉；
    - 若发现伪造条款引用：清除非法引用并补齐真实召回出处；
    - 若缺少条款引用：自动在文末追加可溯源的真实条款出处列表。
    """
    check = verify_citations(
        answer=answer,
        allowed_citations=rag_result.allowed_citations,
        abstained=rag_result.abstained,
    )
    if check.passed:
        return answer, check

    if rag_result.abstained:
        safe_answer = (
            rag_result.abstain_message
            or "当前实验室知识库暂未收录该问题对应的规章或操作手册，无法确认，请联系实验室管理员核实。"
        )
        return safe_answer, verify_citations(safe_answer, [], abstained=True)

    fixed = answer.strip()
    # 移除所有不在白名单里的伪造 [文档 §x.y] 与非法裸条款号
    if check.invalid_citations:
        for bad in check.invalid_citations:
            fixed = fixed.replace(bad, "")
        fixed = re.sub(r"\s{2,}", " ", fixed).strip()

    # 若清理后仍缺少合法引用，补齐 Top-K 召回出处
    post_check = verify_citations(fixed, rag_result.allowed_citations, abstained=False)
    if not post_check.valid_citations and rag_result.allowed_citations:
        refs = "、".join(rag_result.allowed_citations[:3])
        fixed = f"{fixed}\n\n依据条款：{refs}"
        post_check = verify_citations(fixed, rag_result.allowed_citations, abstained=False)

    return fixed, post_check
