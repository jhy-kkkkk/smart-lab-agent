"""Step 1 单元测试：Markdown 标题层级父子分块器与强制条款引用守护。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.services.rag.citation_verifier import (
    ParentEvidence,
    RAGSearchResult,
    enforce_citations,
    verify_citations,
)
from app.services.rag.hierarchical_chunker import (
    build_hierarchical_chunks,
    compute_corpus_fingerprint,
    parse_markdown_document,
)


class TestHierarchicalRAGUnits(unittest.TestCase):
    def test_parse_markdown_parent_child_hierarchy(self):
        sample_md = (
            "# 测试仪器 SOP 手册\n\n"
            "> 编号：TEST-01\n\n"
            "## 1. 安全准入\n\n"
            "### §1.1 资质要求\n"
            + ("操作该仪器必须持有 `chem_safety_l1` 资质，并完成线下实操考核。" * 15)
            + "\n\n## 2. 异常处理\n\n"
            "### §2.1 急停流程\n"
            "发现剧烈震动立即按下红色急停键并退至 2 米外等待停转。\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test_sop.md"
            p.write_text(sample_md, encoding="utf-8")
            parents, children = parse_markdown_document(p, child_max_chars=180, child_overlap_chars=40)

        self.assertEqual(len(parents), 2)
        self.assertEqual(parents[0].clause_id, "§1.1")
        self.assertEqual(parents[0].citation_tag, "[测试仪器 SOP 手册 §1.1]")
        self.assertIn("1. 安全准入", parents[0].section_path)
        # 长条款应被切分为多个 Child，且每个 Child 携带面包屑前缀
        c0 = [c for c in children if c.parent_id == parents[0].parent_id]
        self.assertGreaterEqual(len(c0), 2)
        self.assertTrue(all(c.embedded_text.startswith("[测试仪器 SOP 手册 >") for c in c0))

    def test_corpus_fingerprint_changes_on_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f = d / "doc.md"
            f.write_text("# A\n### §1.1\n内容一", encoding="utf-8")
            fp1 = compute_corpus_fingerprint(d)
            f.write_text("# A\n### §1.1\n内容二", encoding="utf-8")
            fp2 = compute_corpus_fingerprint(d)
            self.assertNotEqual(fp1, fp2)

    def test_kb_directory_chunks_integrity(self):
        kb_dir = BASE_DIR / "data" / "kb"
        parents, children = build_hierarchical_chunks(kb_dir)
        self.assertGreaterEqual(len(parents), 45)
        self.assertGreater(len(children), len(parents))
        self.assertTrue(all(p.citation_tag.startswith("[") and "§" in p.citation_tag for p in parents))

    def test_citation_verifier_and_enforcer(self):
        rag_ok = RAGSearchResult(
            query="配平误差上限？",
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
                    score=0.9,
                    dense_score=0.82,
                    lexical_bonus=0.08,
                    content="对称两管质量偏差须 ≤ 0.1g。",
                )
            ],
        )
        # 1) 合法引用通过
        v1 = verify_citations("偏差须 ≤ 0.1g [高速离心机与化学实验 SOP 手册 §2.1]。", rag_ok.allowed_citations)
        self.assertTrue(v1.passed)

        # 2) 漏引用检出并由 enforce 自动补齐
        v2 = verify_citations("偏差须 ≤ 0.1g。", rag_ok.allowed_citations)
        self.assertFalse(v2.passed)
        self.assertTrue(v2.missing_citation)
        fixed2, v2_post = enforce_citations("偏差须 ≤ 0.1g。", rag_ok)
        self.assertTrue(v2_post.passed)
        self.assertIn("[高速离心机与化学实验 SOP 手册 §2.1]", fixed2)

        # 3) 伪造条款号检出并剔除
        bad_draft = "偏差须 ≤ 0.1g [高速离心机与化学实验 SOP 手册 §9.9]。"
        v3 = verify_citations(bad_draft, rag_ok.allowed_citations)
        self.assertFalse(v3.passed)
        fixed3, v3_post = enforce_citations(bad_draft, rag_ok)
        self.assertTrue(v3_post.passed)
        self.assertNotIn("§9.9", fixed3)

        # 4) 超纲拒答场景禁止编造答案与条款
        rag_abstain = RAGSearchResult(
            query="核磁共振仪 NMR 参数？",
            abstained=True,
            abstain_reason="未收录实体 NMR",
            abstain_message="当前实验室知识库暂未收录核磁共振仪 NMR，请联系实验室管理员核实。",
            allowed_citations=[],
        )
        fixed4, v4_post = enforce_citations("液氦保持 60% 以上 [实验室安全管理总则 §1.2]。", rag_abstain)
        self.assertTrue(v4_post.passed)
        self.assertIn("暂未收录", fixed4)
        self.assertNotIn("§1.2", fixed4)


if __name__ == "__main__":
    unittest.main()
