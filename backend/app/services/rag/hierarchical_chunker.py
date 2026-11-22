"""Markdown 标题层级解析与父子分块器（Hierarchical Parent-Child Chunker）。

核心设计：
1. 按 Markdown 标题树（H1 文档标题 -> H2 大章 -> H3 细则条款）解析长文档；
2. Parent Chunk（父块）：以完整 H3 条款（或无 H3 的 H2 章节）为单位，完整保留前提条件、例外条款与数值规范；
3. Child Chunk（子块）：将每个 Parent 细切为 220~260 字（overlap=50）的向量检索块，并注入
   `[文档名 | 章节面包屑]` 前缀，避免 BGE 512-token 窗口截断并保留结构语义；
4. 自动计算语料指纹，支持语料变更后自动触发索引重建。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pydantic import BaseModel, Field

CHUNKER_VERSION = "v2_hierarchical_parent_child"

_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_H2_RE = re.compile(r"^##\s+(.+?)\s*$")
_H3_RE = re.compile(r"^###\s+(.+?)\s*$")
_CLAUSE_ID_RE = re.compile(r"(§\d+(?:\.\d+)*)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")


class ParentChunk(BaseModel):
    parent_id: str
    source_file: str
    doc_title: str
    h2_title: str
    h3_title: str
    clause_id: str
    section_path: str
    citation_tag: str
    content: str
    char_count: int


class ChildChunk(BaseModel):
    child_id: str
    parent_id: str
    source_file: str
    doc_title: str
    clause_id: str
    section_path: str
    citation_tag: str
    chunk_index: int
    raw_text: str
    embedded_text: str


def _extract_clause_id(heading: str, fallback_idx: int) -> str:
    match = _CLAUSE_ID_RE.search(heading)
    if match:
        return match.group(1)
    return f"§0.{fallback_idx}"


def _split_into_child_texts(
    text: str,
    max_chars: int = 240,
    overlap_chars: int = 50,
) -> list[str]:
    """按段落与中文句界做语义完整的子块滑窗切分。"""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    units: list[str] = []
    for para in cleaned.split("\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            units.append(para)
        else:
            # 长段落再按句子拆分
            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sents:
                if len(sent) <= max_chars:
                    units.append(sent)
                else:
                    # 极端超长单句兜底切分
                    step = max(80, max_chars - overlap_chars)
                    for i in range(0, len(sent), step):
                        units.append(sent[i : i + max_chars])

    chunks: list[str] = []
    buf = ""
    for unit in units:
        sep = "\n" if buf else ""
        if len(buf) + len(sep) + len(unit) <= max_chars:
            buf = f"{buf}{sep}{unit}"
        else:
            if buf:
                chunks.append(buf)
                tail = buf[-overlap_chars:].strip() if overlap_chars > 0 else ""
                buf = f"{tail}\n{unit}".strip() if tail and len(tail) + len(unit) + 1 <= max_chars else unit
            else:
                buf = unit
    if buf:
        chunks.append(buf)
    return chunks


def parse_markdown_document(
    path: Path,
    child_max_chars: int = 240,
    child_overlap_chars: int = 50,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """解析单个 Markdown 文档为 ParentChunk 列表与 ChildChunk 列表。"""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    doc_title = path.stem
    current_h2 = "总则"
    current_h3 = ""
    current_lines: list[str] = []
    fallback_clause_counter = 0

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    def flush_section():
        nonlocal fallback_clause_counter
        body = "\n".join(current_lines).strip()
        if not body:
            return
        # 跳过纯元信息引用行（如顶部文档编号）
        non_meta_lines = [ln for ln in body.splitlines() if not ln.strip().startswith(">")]
        if not "\n".join(non_meta_lines).strip():
            return

        fallback_clause_counter += 1
        heading = current_h3 or current_h2
        clause_id = _extract_clause_id(heading, fallback_clause_counter)
        section_path = (
            f"{doc_title} > {current_h2} > {current_h3}"
            if current_h3
            else f"{doc_title} > {current_h2}"
        )
        citation_tag = f"[{doc_title} {clause_id}]"
        parent_id = f"{path.stem}::{clause_id}"
        # 确保 parent_id 唯一
        existing_ids = {p.parent_id for p in parents}
        if parent_id in existing_ids:
            parent_id = f"{parent_id}_{fallback_clause_counter}"

        full_parent_content = f"### {heading}\n{body}" if current_h3 else f"## {current_h2}\n{body}"
        parent = ParentChunk(
            parent_id=parent_id,
            source_file=path.name,
            doc_title=doc_title,
            h2_title=current_h2,
            h3_title=current_h3,
            clause_id=clause_id,
            section_path=section_path,
            citation_tag=citation_tag,
            content=full_parent_content,
            char_count=len(full_parent_content),
        )
        parents.append(parent)

        child_texts = _split_into_child_texts(
            body,
            max_chars=child_max_chars,
            overlap_chars=child_overlap_chars,
        )
        for idx, c_text in enumerate(child_texts):
            embedded_text = f"[{section_path}]\n{c_text}"
            children.append(
                ChildChunk(
                    child_id=f"{parent_id}::c{idx}",
                    parent_id=parent_id,
                    source_file=path.name,
                    doc_title=doc_title,
                    clause_id=clause_id,
                    section_path=section_path,
                    citation_tag=citation_tag,
                    chunk_index=idx,
                    raw_text=c_text,
                    embedded_text=embedded_text,
                )
            )

    for line in lines:
        m1 = _H1_RE.match(line)
        if m1:
            flush_section()
            doc_title = m1.group(1).strip()
            current_lines = []
            continue

        m2 = _H2_RE.match(line)
        if m2:
            flush_section()
            current_h2 = m2.group(1).strip()
            current_h3 = ""
            current_lines = []
            continue

        m3 = _H3_RE.match(line)
        if m3:
            flush_section()
            current_h3 = m3.group(1).strip()
            current_lines = []
            continue

        current_lines.append(line)

    flush_section()
    return parents, children


def build_hierarchical_chunks(
    kb_dir: Path,
    child_max_chars: int = 240,
    child_overlap_chars: int = 50,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """扫描整个知识库目录并构建全部 Parent/Child 分块。"""
    all_parents: list[ParentChunk] = []
    all_children: list[ChildChunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        p_list, c_list = parse_markdown_document(
            path,
            child_max_chars=child_max_chars,
            child_overlap_chars=child_overlap_chars,
        )
        all_parents.extend(p_list)
        all_children.extend(c_list)
    return all_parents, all_children


def compute_corpus_fingerprint(kb_dir: Path) -> str:
    """基于文档路径、大小、内容与分块器版本计算 SHA-256 指纹，用于自动增量/重建检测。"""
    hasher = hashlib.sha256()
    hasher.update(CHUNKER_VERSION.encode("utf-8"))
    for path in sorted(kb_dir.glob("*.md")):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()
