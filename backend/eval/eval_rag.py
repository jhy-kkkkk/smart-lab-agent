"""Step 1 长文档 RAG 三组消融对比评测 + CitationVerifier 校验测试。

对照组：
1. baseline_whole_doc：严格复现原 kb_service.py（整文件单块入库 + L2 距离 1/(1+dist)>=0.5 取 Top-2，无拒答与条款定位）
2. ablation_fixed_chunk：400 字固定滑窗分块（无标题树层级、无父子回溯、无双门控超纲拒答）
3. ours_hierarchical_parent_child：Markdown 标题树父子块 + 词法/实体加权 + 双门控超纲拒答 + 强制条款引用守护

运行方式（在 backend 目录）：
    python eval/eval_rag.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import chromadb
from chromadb.utils import embedding_functions

from app.services import kb_service
from app.services.rag.citation_verifier import (
    ParentEvidence,
    RAGSearchResult,
    enforce_citations,
    verify_citations,
)

KB_DIR = BASE_DIR / "data" / "kb"
DATASET_PATH = BASE_DIR / "eval" / "rag_eval_dataset.json"
REPORT_PATH = BASE_DIR / "eval" / "rag_ablation_report.json"


def _get_shared_embedding_fn():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-small-zh-v1.5",
        local_files_only=True,
    )


def _eval_baseline_whole_doc(dataset: list[dict], emb_fn) -> dict:
    """严格复现改造前 kb_service.py：整文件入库 + L2 距离 1/(1+dist)>=0.5 Top-2。"""
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection("baseline_whole")
    except Exception:
        pass
    col = client.create_collection(name="baseline_whole", embedding_function=emb_fn)
    ids, docs, metas = [], [], []
    for p in sorted(KB_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8").strip()
        ids.append(p.stem)
        docs.append(txt)
        metas.append({"source": p.name})
    col.add(ids=ids, documents=docs, metadatas=metas)

    in_domain = [d for d in dataset if not d["should_abstain"]]
    oos = [d for d in dataset if d["should_abstain"]]

    doc_hit_at_2 = 0
    clause_localized_at_3 = 0
    tail_hit = 0
    tail_total = sum(1 for d in in_domain if d["category"] == "detail_tail")
    ctx_chars = []
    oos_abstained = 0
    false_abstain = 0

    for item in dataset:
        res = col.query(query_texts=[item["query"]], n_results=min(5, col.count()))
        r_docs = res["documents"][0]
        r_metas = res["metadatas"][0]
        r_dists = res["distances"][0]

        parts = []
        for doc, meta, dist in zip(r_docs, r_metas, r_dists):
            score = 1 / (1 + dist)
            if score < 0.5:
                continue
            parts.append({"score": score, "source": meta["source"], "content": doc})
        parts.sort(key=lambda x: x["score"], reverse=True)
        top2 = parts[:2]

        abstained = len(top2) == 0
        if item["should_abstain"]:
            if abstained:
                oos_abstained += 1
        else:
            if abstained:
                false_abstain += 1
            else:
                ctx_chars.append(sum(len(x["content"]) for x in top2))
                sources = [x["source"] for x in top2]
                if item["expected_doc"] in sources:
                    doc_hit_at_2 += 1
                    if item["category"] == "detail_tail":
                        tail_hit += 1
                clause_localized_at_3 += 0

    return {
        "strategy": "baseline_whole_doc (原 kb_service)",
        "in_domain_total": len(in_domain),
        "oos_total": len(oos),
        "doc_recall_at_k": round(doc_hit_at_2 / len(in_domain), 4),
        "clause_hit_at_1": 0.0,
        "clause_hit_at_3": round(clause_localized_at_3 / len(in_domain), 4),
        "detail_tail_clause_recall_at_3": 0.0,
        "detail_tail_doc_recall_at_2": round(tail_hit / tail_total, 4),
        "oos_abstention_accuracy": round(oos_abstained / len(oos), 4),
        "false_abstention_rate": round(false_abstain / len(in_domain), 4),
        "avg_returned_context_chars": round(sum(ctx_chars) / max(1, len(ctx_chars)), 1),
        "supports_clause_citation": False,
    }


def _eval_fixed_chunk(dataset: list[dict], emb_fn, chunk_size: int = 400, overlap: int = 60) -> dict:
    """消融对照组：常规 400 字定长切分（无标题层级树、无父子回溯、无双门控拒答）。"""
    client = chromadb.EphemeralClient()
    try:
        client.delete_collection("ablation_fixed")
    except Exception:
        pass
    col = client.create_collection(
        name="ablation_fixed",
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )
    ids, docs, metas = [], [], []
    step = chunk_size - overlap
    for p in sorted(KB_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8")
        for idx, start in enumerate(range(0, len(txt), step)):
            seg = txt[start : start + chunk_size].strip()
            if not seg:
                continue
            ids.append(f"{p.stem}_f{idx}")
            docs.append(seg)
            metas.append({"source": p.name})
    col.add(ids=ids, documents=docs, metadatas=metas)

    in_domain = [d for d in dataset if not d["should_abstain"]]
    oos = [d for d in dataset if d["should_abstain"]]
    tail_total = sum(1 for d in in_domain if d["category"] == "detail_tail")

    clause_hit_1 = 0
    clause_hit_3 = 0
    tail_hit_3 = 0
    kw_complete_3 = 0
    ctx_chars = []
    oos_abstained = 0
    false_abstain = 0

    for item in dataset:
        res = col.query(query_texts=[item["query"]], n_results=3)
        r_docs = res["documents"][0]
        r_metas = res["metadatas"][0]
        r_dists = res["distances"][0]
        sims = [max(0.0, 1.0 - float(d)) for d in r_dists]
        abstained = not sims or sims[0] < 0.50

        if item["should_abstain"]:
            if abstained:
                oos_abstained += 1
        else:
            if abstained:
                false_abstain += 1
            else:
                ctx_chars.append(sum(len(c) for c in r_docs))
                def _chunk_hits(chunk_text: str, meta_src: str) -> bool:
                    if meta_src != item["expected_doc"]:
                        return False
                    return any(cl in chunk_text for cl in item["expected_clauses"])

                if _chunk_hits(r_docs[0], r_metas[0]["source"]):
                    clause_hit_1 += 1
                hit3 = any(_chunk_hits(c, m["source"]) for c, m in zip(r_docs, r_metas))
                if hit3:
                    clause_hit_3 += 1
                    if item["category"] == "detail_tail":
                        tail_hit_3 += 1
                joined = "\n".join(r_docs)
                if all(kw in joined for kw in item["expected_keywords"]):
                    kw_complete_3 += 1

    return {
        "strategy": "ablation_fixed_chunk (400字定长滑窗)",
        "chunk_count": col.count(),
        "in_domain_total": len(in_domain),
        "oos_total": len(oos),
        "clause_hit_at_1": round(clause_hit_1 / len(in_domain), 4),
        "clause_hit_at_3": round(clause_hit_3 / len(in_domain), 4),
        "detail_tail_clause_recall_at_3": round(tail_hit_3 / tail_total, 4),
        "keyword_completeness_at_3": round(kw_complete_3 / len(in_domain), 4),
        "oos_abstention_accuracy": round(oos_abstained / len(oos), 4),
        "false_abstention_rate": round(false_abstain / len(in_domain), 4),
        "avg_returned_context_chars": round(sum(ctx_chars) / max(1, len(ctx_chars)), 1),
        "supports_clause_citation": False,
    }


def _eval_ours_hierarchical(dataset: list[dict]) -> tuple[dict, list[dict]]:
    """评测升级后的层级父子块 RAG（kb_service）。"""
    index_stats = kb_service.rebuild_index()

    in_domain = [d for d in dataset if not d["should_abstain"]]
    oos = [d for d in dataset if d["should_abstain"]]
    tail_total = sum(1 for d in in_domain if d["category"] == "detail_tail")

    clause_hit_1 = 0
    clause_hit_3 = 0
    tail_hit_3 = 0
    kw_complete_3 = 0
    ctx_chars = []
    oos_abstained = 0
    false_abstain = 0
    details = []

    for item in dataset:
        res = kb_service.search_structured(item["query"], top_k=3)
        rec = {
            "id": item["id"],
            "category": item["category"],
            "should_abstain": item["should_abstain"],
            "abstained": res.abstained,
            "abstain_reason": res.abstain_reason,
            "top_score": res.top_score,
            "top_dense_score": res.top_dense_score,
            "citations": res.allowed_citations,
        }
        if item["should_abstain"]:
            ok = res.abstained
            if ok:
                oos_abstained += 1
            rec["passed"] = ok
        else:
            if res.abstained:
                false_abstain += 1
                rec["passed"] = False
            else:
                ctx_chars.append(sum(len(ev.content) for ev in res.evidence))
                ev_clauses = [(ev.source_file, ev.clause_id) for ev in res.evidence]
                hit1 = (
                    bool(ev_clauses)
                    and ev_clauses[0][0] == item["expected_doc"]
                    and ev_clauses[0][1] in item["expected_clauses"]
                )
                hit3 = any(
                    src == item["expected_doc"] and cl in item["expected_clauses"]
                    for src, cl in ev_clauses
                )
                if hit1:
                    clause_hit_1 += 1
                if hit3:
                    clause_hit_3 += 1
                    if item["category"] == "detail_tail":
                        tail_hit_3 += 1
                joined = "\n".join(ev.content for ev in res.evidence)
                kw_ok = all(kw in joined for kw in item["expected_keywords"])
                if kw_ok:
                    kw_complete_3 += 1
                rec["hit1"] = hit1
                rec["hit3"] = hit3
                rec["kw_complete"] = kw_ok
                rec["passed"] = hit3 and kw_ok
        details.append(rec)

    summary = {
        "strategy": "ours_hierarchical_parent_child (父子块+双门控拒答+引用守护)",
        "parent_count": index_stats["parent_count"],
        "child_count": index_stats["child_count"],
        "in_domain_total": len(in_domain),
        "oos_total": len(oos),
        "clause_hit_at_1": round(clause_hit_1 / len(in_domain), 4),
        "clause_hit_at_3": round(clause_hit_3 / len(in_domain), 4),
        "detail_tail_clause_recall_at_3": round(tail_hit_3 / tail_total, 4),
        "keyword_completeness_at_3": round(kw_complete_3 / len(in_domain), 4),
        "oos_abstention_accuracy": round(oos_abstained / len(oos), 4),
        "false_abstention_rate": round(false_abstain / len(in_domain), 4),
        "avg_returned_context_chars": round(sum(ctx_chars) / max(1, len(ctx_chars)), 1),
        "supports_clause_citation": True,
    }
    return summary, details


def _eval_citation_verifier() -> dict:
    """针对 CitationVerifier + enforce_citations 的 10 组边界用例实测。"""
    sample_rag = RAGSearchResult(
        query="离心机配平偏差上限是多少？",
        abstained=False,
        allowed_citations=["[高速离心机与化学实验 SOP 手册 §2.1]"],
        evidence=[
            ParentEvidence(
                parent_id="03::§2.1",
                doc_title="高速离心机与化学实验 SOP 手册",
                source_file="03_高速离心机与化学实验SOP手册.md",
                clause_id="§2.1",
                section_path="高速离心机与化学实验 SOP 手册 > 2. 样品配平 > §2.1",
                citation_tag="[高速离心机与化学实验 SOP 手册 §2.1]",
                score=0.86,
                dense_score=0.78,
                lexical_bonus=0.08,
                content="对称两管总质量偏差 ≤ 0.1g。",
            )
        ],
    )
    abstain_rag = RAGSearchResult(
        query="核磁共振仪 NMR 怎么操作？",
        abstained=True,
        abstain_reason="未收录实体 NMR",
        abstain_message="当前实验室知识库暂未收录核磁共振仪 NMR 的操作手册，请联系实验室管理员核实。",
        allowed_citations=[],
    )

    cases = [
        # (name, rag, draft_answer, expect_initial_pass)
        ("valid_exact_citation", sample_rag, "对称两管质量偏差须 ≤ 0.1g [高速离心机与化学实验 SOP 手册 §2.1]。", True),
        ("missing_citation", sample_rag, "对称两管质量偏差不能超过 0.1g。", False),
        ("fabricated_clause_bracket", sample_rag, "偏差不超过 0.1g [高速离心机与化学实验 SOP 手册 §9.9]。", False),
        ("fabricated_bare_clause", sample_rag, "根据 §8.4 规定，偏差不超过 0.1g [高速离心机与化学实验 SOP 手册 §2.1]。", False),
        ("wrong_doc_name", sample_rag, "偏差不超过 0.1g [实验室安全管理总则 §2.1]。", False),
        ("valid_abstain", abstain_rag, "当前实验室知识库暂未收录核磁共振仪 NMR 的相关规范，请联系实验室管理员。", True),
        ("abstain_hallucinated_answer", abstain_rag, "核磁共振仪需要保持液氦液位在 60% 以上。", False),
        ("abstain_fabricated_clause", abstain_rag, "知识库未收录该设备，但可参考 [实验室安全管理总则 §1.2]。", False),
    ]

    detect_correct = 0
    enforced_pass = 0
    for _, rag, draft, expect_pass in cases:
        v = verify_citations(draft, rag.allowed_citations, rag.abstained)
        if v.passed == expect_pass:
            detect_correct += 1
        fixed_text, post_v = enforce_citations(draft, rag)
        if post_v.passed:
            enforced_pass += 1

    return {
        "total_cases": len(cases),
        "violation_detection_accuracy": round(detect_correct / len(cases), 4),
        "post_enforce_compliance_rate": round(enforced_pass / len(cases), 4),
    }


def main():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    emb_fn = _get_shared_embedding_fn()

    baseline = _eval_baseline_whole_doc(dataset, emb_fn)
    fixed = _eval_fixed_chunk(dataset, emb_fn)
    ours, details = _eval_ours_hierarchical(dataset)
    verifier = _eval_citation_verifier()

    failed_cases = [d for d in details if not d["passed"]]

    report = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_size": len(dataset),
        "ablation_comparison": {
            "baseline_whole_doc": baseline,
            "ablation_fixed_chunk": fixed,
            "ours_hierarchical_parent_child": ours,
        },
        "citation_verifier_eval": verifier,
        "failed_cases": failed_cases,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
