"""实验室长文档层级 RAG 知识库服务门面。

保留原有 `warmup()` 与 `search(query)` 兼容接口，同时对外提供：
- `search_structured(query, top_k=3) -> RAGSearchResult`
- `verify_answer_citations(answer, rag_result)`
- `enforce_answer_citations(answer, rag_result)`
- `rebuild_index()`
"""

from __future__ import annotations

from app.config import BASE_DIR
from app.services.rag.citation_verifier import (
    CitationVerificationResult,
    RAGSearchResult,
    enforce_citations,
    verify_citations,
)
from app.services.rag.retriever import HierarchicalKBRetriever

KB_DIR = BASE_DIR / "data" / "kb"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
INDEX_DIR = BASE_DIR / "data" / "kb_index"

_retriever: HierarchicalKBRetriever | None = None


def get_retriever() -> HierarchicalKBRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HierarchicalKBRetriever(
            kb_dir=KB_DIR,
            chroma_dir=CHROMA_DIR,
            index_dir=INDEX_DIR,
        )
    return _retriever


def search_structured(query: str, top_k: int = 3) -> RAGSearchResult:
    """执行层级父子块检索并返回结构化证据/拒答结果。"""
    return get_retriever().search(query=query, top_k=top_k)


def search(query: str, top_k: int = 3) -> str:
    """兼容旧接口：返回含强制引用提示的父块证据文本或标准化超纲拒答文案。"""
    result = search_structured(query=query, top_k=top_k)
    return result.formatted_context


def verify_answer_citations(
    answer: str,
    rag_result: RAGSearchResult,
) -> CitationVerificationResult:
    return verify_citations(
        answer=answer,
        allowed_citations=rag_result.allowed_citations,
        abstained=rag_result.abstained,
    )


def enforce_answer_citations(
    answer: str,
    rag_result: RAGSearchResult,
) -> tuple[str, CitationVerificationResult]:
    return enforce_citations(answer=answer, rag_result=rag_result)


def rebuild_index() -> dict:
    retriever = get_retriever()
    retriever.ensure_indexed(force_rebuild=True)
    return retriever.stats()


def warmup():
    """启动时预热向量库、父子索引和 Embedding 模型。"""
    get_retriever().warmup()
