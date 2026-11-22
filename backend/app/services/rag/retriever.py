"""层级父子块检索引擎与双门控超纲拒答（Hierarchical Parent-Child Retriever）。

核心流程：
1. 启动/语料变更时自动按 Markdown 标题树构建 Parent/Child 索引并持久化；
2. 检索阶段：Chroma Child 余弦语义召回 + 条款号/专有实体轻量加权 -> 聚合回溯至完整 Parent 条款；
3. 双门控超纲拒答：
   - Gate 1（语义置信度门槛）：Top-1 余弦相似度低于阈值直接拒答；
   - Gate 2（专有仪器/英文缩写实体覆盖度门槛）：若 query 明确询问某具体设备/缩写（如 NMR、XRD、扫描电镜），
     但该实体在整套知识库语料中零覆盖，拦截因共享“实验室/操作/预约”背景词产生的向量假阳性并触发确定性拒答。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from app.services.rag.citation_verifier import ParentEvidence, RAGSearchResult
from app.services.rag.hierarchical_chunker import (
    ChildChunk,
    ParentChunk,
    build_hierarchical_chunks,
    compute_corpus_fingerprint,
)

# 离线优先加载本地缓存的 BGE 模型，避免无外网时阻塞
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_CLAUSE_RE = re.compile(r"§\d+(?:\.\d+)*")
_TECH_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-\.]{1,}|[0-9]+(?:\.[0-9]+)?(?:nm|rpm|kg|cm|mm|mL|mg|W|V|G|℃|%|分钟|小时|天)", re.I)
# 匹配具体仪器/精密设备名（不含泛化的“实验室”），且避免跨虚词/动词贪婪匹配
_INSTRUMENT_ENTITY_RE = re.compile(
    r"((?:核磁共振|扫描电子|透射电子|X\s*射线|气相色谱质谱联用|气相色谱|液相色谱|傅里叶红外|高压蒸汽|超净|激光共聚焦|原子力|质谱|光谱|色谱|衍射|共振|电子|光学|荧光|高速|冷冻|恒温|真空|精密|超算|机械|氦氖|深度|激光|移液|示波|信号|万用|稳压|分光|电子天|通风|培养|灭菌|电)?[\u4e00-\u9fa5A-Za-z0-9]{1,6}(?:仪|显微镜|离心机|机械臂|激光器|工作台|灭菌锅|光谱仪|色谱仪|质谱仪|衍射仪|共振仪|电镜|超算|反应器|烘箱|培养箱|通风橱|示波器|天平|雷达|相机|服务器))"
)
_CLAUSE_BOUNDARY_RE = re.compile(r"(?:^|[，,。；;、\s]|的|和|与|或|在|用|把|将|去|给|问|查|约|预约|操作|使用|离开|进入|开启|关闭|属于)")
_GENERIC_INSTRUMENT_WORDS = {
    "实验室", "实验设备", "精密仪器", "精密设备", "仪器设备", "大型仪器", "常规设备",
    "普通设备", "高危设备", "设备仪器", "训练服务器", "计算服务器", "激光雷达",
}
# 常见查询泛化词（不作为强区分词法加分）
_GENERIC_QUERY_WORDS = {
    "实验室", "设备", "仪器", "预约", "规则", "规定", "规范", "要求", "怎么", "如何",
    "可以", "能否", "是否", "什么", "哪些", "多少", "请问", "一下", "需要", "应该",
    "使用", "操作", "安全", "管理", "手册", "总则", "细则",
}

# 英文缩写/专有实体中属于通用口语、不触发未收录实体拒答的白名单
_IGNORE_TECH_TOKENS = {
    "ai", "sop", "rag", "llm", "ok", "id", "ui", "pdf", "md", "faq", "vs", "top", "api",
    "ppe", "msds", "ros", "ros2", "sdk", "usb", "dc", "vpn", "nas", "pid", "oom", "gpu",
    "cpu", "cuda", "bf16", "fp16", "docker", "conda", "nvme", "ssh", "rtx",
}


class HierarchicalKBRetriever:
    def __init__(
        self,
        kb_dir: Path,
        chroma_dir: Path,
        index_dir: Path,
        collection_name: str = "lab_kb_hierarchical_v2",
        embedding_model: str = "BAAI/bge-small-zh-v1.5",
        dense_abstain_threshold: float = 0.56,
        final_abstain_threshold: float = 0.58,
        child_max_chars: int = 240,
        child_overlap_chars: int = 50,
    ):
        self.kb_dir = kb_dir
        self.chroma_dir = chroma_dir
        self.index_dir = index_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.dense_abstain_threshold = dense_abstain_threshold
        self.final_abstain_threshold = final_abstain_threshold
        self.child_max_chars = child_max_chars
        self.child_overlap_chars = child_overlap_chars

        self._embedding_fn = None
        self._collection = None
        self._parents: dict[str, ParentChunk] = {}
        self._corpus_full_text_lower: str = ""
        self._doc_titles: list[str] = []

    def _get_embedding_fn(self):
        if self._embedding_fn is None:
            self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.embedding_model,
                local_files_only=True,
            )
        return self._embedding_fn

    def _load_parent_store(self) -> bool:
        parents_file = self.index_dir / "parents.json"
        if not parents_file.exists():
            return False
        raw = json.loads(parents_file.read_text(encoding="utf-8"))
        self._parents = {item["parent_id"]: ParentChunk(**item) for item in raw}
        self._refresh_corpus_cache()
        return True

    def _refresh_corpus_cache(self):
        self._corpus_full_text_lower = "\n".join(
            f"{p.doc_title}\n{p.section_path}\n{p.content}" for p in self._parents.values()
        ).lower()
        self._doc_titles = sorted({p.doc_title for p in self._parents.values()})

    def ensure_indexed(self, force_rebuild: bool = False):
        """确保 Parent 索引与 Chroma Child 集合与当前语料指纹一致。"""
        if self._collection is not None and self._parents and not force_rebuild:
            return self._collection

        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        fingerprint = compute_corpus_fingerprint(self.kb_dir)
        manifest_file = self.index_dir / "manifest.json"
        client = chromadb.PersistentClient(path=str(self.chroma_dir))

        need_rebuild = force_rebuild
        if not need_rebuild and manifest_file.exists():
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                if manifest.get("fingerprint") != fingerprint:
                    need_rebuild = True
            except Exception:
                need_rebuild = True
        else:
            need_rebuild = True

        if not need_rebuild:
            try:
                col = client.get_or_create_collection(
                    name=self.collection_name,
                    embedding_function=self._get_embedding_fn(),
                    metadata={"hnsw:space": "cosine"},
                )
                if col.count() > 0 and self._load_parent_store():
                    self._collection = col
                    return col
                need_rebuild = True
            except Exception:
                need_rebuild = True

        # 重建层级父子索引
        parents, children = build_hierarchical_chunks(
            self.kb_dir,
            child_max_chars=self.child_max_chars,
            child_overlap_chars=self.child_overlap_chars,
        )
        try:
            client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        col = client.create_collection(
            name=self.collection_name,
            embedding_function=self._get_embedding_fn(),
            metadata={"hnsw:space": "cosine"},
        )
        if children:
            col.add(
                ids=[c.child_id for c in children],
                documents=[c.embedded_text for c in children],
                metadatas=[
                    {
                        "parent_id": c.parent_id,
                        "source_file": c.source_file,
                        "doc_title": c.doc_title,
                        "clause_id": c.clause_id,
                        "section_path": c.section_path,
                        "citation_tag": c.citation_tag,
                        "chunk_index": c.chunk_index,
                    }
                    for c in children
                ],
            )

        parents_file = self.index_dir / "parents.json"
        parents_file.write_text(
            json.dumps([p.model_dump() for p in parents], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest_file.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "parent_count": len(parents),
                    "child_count": len(children),
                    "collection_name": self.collection_name,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        self._parents = {p.parent_id: p for p in parents}
        self._refresh_corpus_cache()
        self._collection = col
        return col

    def _detect_uncovered_specific_entities(self, query: str) -> list[str]:
        """检测 query 中是否明确询问了整套知识库完全未提及的专有设备或英文缩写实体。"""
        missing: list[str] = []

        # 1. 检测英文专有缩写（>=2 字母，如 NMR / XRD / TEM / SEM / FTIR / HPLC）
        for tok in re.findall(r"\b[A-Za-z]{2,10}(?:[0-9]+)?\b", query):
            low = tok.lower()
            if low in _IGNORE_TECH_TOKENS:
                continue
            if low not in self._corpus_full_text_lower:
                missing.append(tok)

        # 2. 检测中文具体仪器/设备实体（如 核磁共振仪、扫描电子显微镜、超净工作台、高压灭菌锅）
        for match in _INSTRUMENT_ENTITY_RE.findall(query):
            raw_ent = match.strip()
            # 按中文虚词/动词边界截断，只保留核心设备名
            parts = [p for p in _CLAUSE_BOUNDARY_RE.split(raw_ent) if p]
            ent = parts[-1] if parts else raw_ent
            if ent in _GENERIC_QUERY_WORDS or ent in _GENERIC_INSTRUMENT_WORDS or len(ent) < 3:
                continue
            ent_low = ent.lower()
            if ent_low in self._corpus_full_text_lower:
                continue
            if ent.endswith("电镜") or "电子显微镜" in ent:
                if "电子显微镜" not in self._corpus_full_text_lower and "电镜" not in self._corpus_full_text_lower:
                    missing.append(ent)
                continue
            # 检查去掉前缀修饰后的核心设备后缀（>=3字且非泛指词）是否已收录
            core_covered = False
            for suffix_len in (4, 3):
                if len(ent) > suffix_len:
                    suf = ent[-suffix_len:]
                    if suf not in ("工作台", "灭菌锅", "共振仪", "衍射仪", "色谱仪", "质谱仪", "光谱仪") and suf.lower() in self._corpus_full_text_lower:
                        core_covered = True
                        break
            if not core_covered:
                missing.append(ent)

        # 去重保持顺序
        return list(dict.fromkeys(missing))

    def _compute_lexical_bonus(self, query: str, parent: ParentChunk) -> float:
        """基于精确条款号、技术规格实体与章节标题信号计算轻量结构化加权分（上限 0.18）。"""
        bonus = 0.0
        q_low = query.lower()
        target_title = f"{parent.doc_title} {parent.h2_title} {parent.h3_title}".lower()
        target_full = f"{target_title} {parent.content}".lower()

        # 1. 精确条款号命中（如 §2.1）
        for clause in _CLAUSE_RE.findall(query):
            if clause == parent.clause_id:
                bonus += 0.16

        # 2. 技术参数/编码/型号精确命中（如 chem_safety_l1, OD4+, 4000rpm, UR5, RTX4090）
        tech_tokens = _TECH_TOKEN_RE.findall(query)
        matched_tech = 0
        for tok in tech_tokens:
            if tok.lower() in target_full:
                matched_tech += 1
        if matched_tech:
            bonus += min(0.10, 0.05 * matched_tech)

        # 3. 标题关键词命中（基于 2~4 字中文片段与去泛化词匹配）
        cn_chunks = re.findall(r"[\u4e00-\u9fa5]{2,}", query)
        title_hits = 0
        body_hits = 0
        seen_terms: set[str] = set()
        for seg in cn_chunks:
            # 切分 2 字和 3 字 n-gram，跳过泛化停用词
            for n in (3, 2):
                for i in range(max(0, len(seg) - n + 1)):
                    gram = seg[i : i + n]
                    if gram in _GENERIC_QUERY_WORDS or gram in seen_terms:
                        continue
                    seen_terms.add(gram)
                    if gram in target_title:
                        title_hits += 1
                    elif gram in target_full:
                        body_hits += 1
        if title_hits:
            bonus += min(0.08, 0.025 * title_hits)
        if body_hits:
            bonus += min(0.04, 0.01 * body_hits)

        return min(0.18, round(bonus, 4))

    def _build_abstain_message(self, reason: str) -> str:
        covered = "、".join(f"《{t}》" for t in self._doc_titles) if self._doc_titles else "实验室规章与 SOP 手册"
        return (
            f"当前实验室知识库暂未收录该问题对应的规章或仪器操作规范（原因：{reason}），"
            f"因此无法提供确切结论，建议直接联系实验室管理员核实。\n"
            f"当前知识库覆盖范围：{covered}。"
        )

    def search(self, query: str, top_k: int = 3) -> RAGSearchResult:
        """执行层级父子块检索，返回结构化证据或确定性超纲拒答结果。"""
        q = (query or "").strip()
        if not q:
            return RAGSearchResult(
                query="",
                abstained=True,
                abstain_reason="查询内容为空",
                abstain_message=self._build_abstain_message("查询内容为空"),
            )

        col = self.ensure_indexed()
        total_children = col.count()
        if total_children == 0 or not self._parents:
            return RAGSearchResult(
                query=q,
                abstained=True,
                abstain_reason="知识库索引为空",
                abstain_message=self._build_abstain_message("知识库索引为空"),
            )

        # Gate 2 前置检查：是否询问了知识库完全未收录的具体仪器/专有缩写
        uncovered = self._detect_uncovered_specific_entities(q)
        if uncovered:
            reason = f"未收录实体 {', '.join(uncovered)}"
            msg = self._build_abstain_message(reason)
            return RAGSearchResult(
                query=q,
                abstained=True,
                abstain_reason=reason,
                abstain_message=msg,
                formatted_context=f"[OUT_OF_SCOPE_ABSTAIN]\n{msg}",
            )

        # 多子问句拆分：当用户在一句话中连续提出多个子问题时，拆分并行召回以防语义稀释
        sub_queries = [
            seg.strip()
            for seg in re.split(r"[？?；;]", q)
            if len(seg.strip()) >= 6
        ]
        query_texts = [q]
        if len(sub_queries) >= 2:
            for sq in sub_queries[:3]:
                if sq not in query_texts:
                    query_texts.append(sq)

        # Child 向量召回
        fetch_n = min(15, total_children)
        res = col.query(query_texts=query_texts, n_results=fetch_n)
        all_metadatas = res.get("metadatas") or []
        all_distances = res.get("distances") or []

        # Child -> Parent 聚合回溯（跨子问句取每个 Parent 的最高语义分，并记录命中的子问句集合）
        parent_agg: dict[str, dict] = {}
        for q_idx, (metadatas, distances) in enumerate(zip(all_metadatas, all_distances)):
            sub_q = query_texts[q_idx]
            for meta, dist in zip(metadatas, distances):
                parent_id = meta.get("parent_id")
                parent = self._parents.get(parent_id)
                if not parent:
                    continue
                dense_sim = max(0.0, min(1.0, 1.0 - float(dist)))
                entry = parent_agg.get(parent_id)
                if entry is None:
                    parent_agg[parent_id] = {
                        "parent": parent,
                        "best_dense": dense_sim,
                        "best_sub_q": sub_q,
                        "matched_children": 1,
                        "matched_q_indices": {q_idx},
                        "per_q_dense": {q_idx: dense_sim},
                    }
                else:
                    entry["matched_children"] += 1
                    entry["matched_q_indices"].add(q_idx)
                    if dense_sim > entry["per_q_dense"].get(q_idx, 0.0):
                        entry["per_q_dense"][q_idx] = dense_sim
                    if dense_sim > entry["best_dense"]:
                        entry["best_dense"] = dense_sim
                        entry["best_sub_q"] = sub_q

        scored: list[ParentEvidence] = []
        for entry in parent_agg.values():
            parent: ParentChunk = entry["parent"]
            dense_score = round(entry["best_dense"], 4)
            lexical_bonus = max(
                self._compute_lexical_bonus(q, parent),
                self._compute_lexical_bonus(entry["best_sub_q"], parent),
            )
            multi_child_bonus = min(0.05, 0.025 * (entry["matched_children"] - 1))
            final_score = round(min(1.0, dense_score + lexical_bonus + multi_child_bonus), 4)
            scored.append(
                ParentEvidence(
                    parent_id=parent.parent_id,
                    doc_title=parent.doc_title,
                    source_file=parent.source_file,
                    clause_id=parent.clause_id,
                    section_path=parent.section_path,
                    citation_tag=parent.citation_tag,
                    score=final_score,
                    dense_score=dense_score,
                    lexical_bonus=lexical_bonus,
                    matched_children=entry["matched_children"],
                    content=parent.content,
                )
            )

        scored.sort(key=lambda x: (x.score, x.dense_score), reverse=True)
        top_dense = scored[0].dense_score if scored else 0.0
        top_score = scored[0].score if scored else 0.0

        # Gate 1 语义置信度拒答门槛（仅当无精确条款号直达且 dense/final 均不足时拒答）
        has_exact_clause_hit = bool(_CLAUSE_RE.search(q)) and bool(scored) and scored[0].lexical_bonus >= 0.15
        if not scored or (
            not has_exact_clause_hit
            and (
                top_dense < self.dense_abstain_threshold
                or top_score < self.final_abstain_threshold
            )
        ):
            reason = f"最高语义相关性 {top_dense:.3f} 低于采信阈值 {self.dense_abstain_threshold:.2f}"
            msg = self._build_abstain_message(reason)
            return RAGSearchResult(
                query=q,
                abstained=True,
                abstain_reason=reason,
                abstain_message=msg,
                top_score=top_score,
                top_dense_score=top_dense,
                formatted_context=f"[OUT_OF_SCOPE_ABSTAIN]\n{msg}",
            )

        # 过滤远低于 Top-1 的弱噪声父块，最多保留 top_k 条完整条款；
        # 若为多子问句查询，先做子问句覆盖选择（Sub-Query Coverage）：确保每个达标子问句的 Top-1 Parent 均被保留
        min_keep_score = max(self.final_abstain_threshold - 0.08, top_score - 0.16)
        selected: list[ParentEvidence] = []
        selected_ids: set[str] = set()

        if len(query_texts) > 1:
            scored_map = {ev.parent_id: ev for ev in scored}
            for q_idx in range(1, len(query_texts)):
                best_for_sub: ParentEvidence | None = None
                best_sub_dense = 0.0
                for pid, entry in parent_agg.items():
                    sub_dense = entry["per_q_dense"].get(q_idx, 0.0)
                    if sub_dense > best_sub_dense:
                        best_sub_dense = sub_dense
                        best_for_sub = scored_map.get(pid)
                if (
                    best_for_sub is not None
                    and best_sub_dense >= self.dense_abstain_threshold
                    and best_for_sub.parent_id not in selected_ids
                ):
                    selected.append(best_for_sub)
                    selected_ids.add(best_for_sub.parent_id)
                if len(selected) >= top_k:
                    break

        for ev in scored:
            if len(selected) >= top_k:
                break
            if ev.parent_id in selected_ids:
                continue
            if ev.score >= min_keep_score:
                selected.append(ev)
                selected_ids.add(ev.parent_id)

        if not selected:
            selected = scored[:1]
        selected.sort(key=lambda x: (x.score, x.dense_score), reverse=True)

        allowed_citations = [ev.citation_tag for ev in selected]
        blocks = []
        for idx, ev in enumerate(selected, start=1):
            blocks.append(
                f"【证据 {idx}】引用标签：{ev.citation_tag}\n"
                f"章节路径：{ev.section_path}\n"
                f"相关度：{ev.score:.3f} (dense={ev.dense_score:.3f}, lexical={ev.lexical_bonus:.3f})\n"
                f"{ev.content}"
            )

        formatted = (
            "以下是从实验室规章与仪器 SOP 知识库检索到的完整条款证据。\n"
            f"【强制引用要求】回答时必须严格使用以下白名单内的条款引用标签：{'、'.join(allowed_citations)}，"
            "禁止编造未列出的条款号或脱离证据外推。\n\n"
            + "\n\n---\n\n".join(blocks)
        )

        return RAGSearchResult(
            query=q,
            abstained=False,
            top_score=top_score,
            top_dense_score=top_dense,
            evidence=selected,
            allowed_citations=allowed_citations,
            formatted_context=formatted,
        )

    def warmup(self):
        col = self.ensure_indexed()
        if col.count() > 0:
            col.query(query_texts=["实验室安全准入规范预热"], n_results=1)

    def stats(self) -> dict:
        col = self.ensure_indexed()
        return {
            "collection_name": self.collection_name,
            "parent_count": len(self._parents),
            "child_count": col.count(),
            "doc_titles": self._doc_titles,
            "dense_abstain_threshold": self.dense_abstain_threshold,
            "final_abstain_threshold": self.final_abstain_threshold,
        }
