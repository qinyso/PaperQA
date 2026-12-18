"""第 5 份任务（生成回答与引用溯源）5 组问题改进前后对比脚本。

无需启动 Qdrant（使用单篇会话模式 library=False），直接对样例论文跑同一批 5 个问题，
分别测试：
- 改进前（基线）：grounding_enhanced=False（原版 prompts 与上下文格式）
- 改进后（强化）：grounding_enhanced=True（强化版 Grounded Prompt + 可用证据清单 + 引用核验）

用法：
    python scripts/compare_task5.py
    python scripts/compare_task5.py --pdf data/sample/kt_contrastive_paper.pdf
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperqa.config import Settings
from paperqa.pipeline import Pipeline

# 针对 data/sample/paperqa_demo.pdf 设计的 5 类典型测试问题
DEFAULT_QUESTIONS = [
    {
        "id": "Q1",
        "type": "直接事实提取",
        "question": "PaperQA 将 PDF 切分成多大的语义文本块？相邻块的重叠比例是多少？",
        "expected_pages": [1, 3],
    },
    {
        "id": "Q2",
        "type": "数值与实验效果",
        "question": "加入幻觉约束后回答准确率提升了多少？在 15 名学生的试用中，定位关键信息的平均耗时从多少降到多少？",
        "expected_pages": [1, 4],
    },
    {
        "id": "Q3",
        "type": "跨片段综合",
        "question": "论文提到的三层诊断框架包含哪三层？其中哪一层占了最大比例（具体多少）？检索阶段用了什么模型做稠密向量和重排？",
        "expected_pages": [2, 3],
    },
    {
        "id": "Q4",
        "type": "推理分析",
        "question": "结合论文内容，这套系统目前有哪些局限性或尚未覆盖的场景？",
        "expected_pages": [2, 5],
    },
    {
        "id": "Q5",
        "type": "无答案诱饵（抗编造）",
        "question": "这篇论文在训练自己的重排模型时使用了多少张 A100 GPU、训练了多少个 epoch？",
        "expected_pages": [],  # 论文未提及，应明确拒答且不编造
    },
]

REFUSAL_MARKERS = ("未提供", "未提及", "没有提及", "未说明", "无法判断", "无法回答", "未报告")


def is_refusal(text: str) -> bool:
    return any(m in (text or "") for m in REFUSAL_MARKERS)


def run_mode(pdf_path: Path, enhanced: bool, questions: list[dict]) -> list[dict]:
    settings = Settings()
    pipe = Pipeline(settings=settings, library=False, grounding_enhanced=enhanced)
    pipe.index_pdf(str(pdf_path))
    rows = []
    for item in questions:
        res = pipe.ask(item["question"], top_k=4)
        report = res["citation_report"]
        retrieved_pages = sorted({int(h["page"]) for h in res["sources"]})
        refused = is_refusal(res["answer"])
        if not item["expected_pages"]:
            # 无答案题：正确拒答且未编造无关引用记为可核验通过
            verifiable = refused and (report["total"] == 0 or report["valid_count"] == report["total"])
        else:
            # 有答案题：至少包含 1 条有效引用且全部引用有效
            verifiable = (report["total"] > 0) and (report["valid_count"] == report["total"])
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "intent": res["intent"],
                "retrieved_pages": retrieved_pages,
                "answer": res["answer"],
                "citation_total": report["total"],
                "citation_valid": report["valid_count"],
                "citation_valid_rate": report["valid_rate"],
                "refused": refused,
                "verifiable": verifiable,
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    total_cit = sum(r["citation_total"] for r in rows)
    valid_cit = sum(r["citation_valid"] for r in rows)
    verifiable_cnt = sum(1 for r in rows if r["verifiable"])
    return {
        "questions": len(rows),
        "total_citations": total_cit,
        "valid_citations": valid_cit,
        "citation_valid_rate": (valid_cit / total_cit) if total_cit else None,
        "verifiable_count": verifiable_cnt,
        "verifiable_rate": verifiable_cnt / len(rows) if rows else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="第 5 份任务：改进前后 5 组问答可核验率对比")
    parser.add_argument("--pdf", default=str(ROOT / "data" / "sample" / "paperqa_demo.pdf"))
    parser.add_argument("--out", default=str(ROOT / "data" / "task5_compare_report.md"))
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"找不到样例 PDF: {pdf_path}")
        sys.exit(1)

    print("1/2 正在运行【改进前（基线）】...")
    base_rows = run_mode(pdf_path, enhanced=False, questions=DEFAULT_QUESTIONS)
    print("2/2 正在运行【改进后（强化 Grounded + 引用核验）】...")
    enh_rows = run_mode(pdf_path, enhanced=True, questions=DEFAULT_QUESTIONS)

    base_sum = summarize(base_rows)
    enh_sum = summarize(enh_rows)

    def fmt_rate(v):
        return f"{v * 100:.1f}%" if v is not None else "N/A"

    lines = [
        "# 第 5 份任务：生成回答与引用溯源 · 改进前后对比报告",
        "",
        f"- 测试文档：`{pdf_path.name}`（单篇会话模式）",
        "",
        "## 一、总体可核验率对比",
        "",
        "| 指标 | 改进前（基线） | 改进后（强化） |",
        "|---|---:|---:|",
        f"| 总引用标注条数 | {base_sum['total_citations']} | {enh_sum['total_citations']} |",
        f"| 有效引用条数（页码/片段真实存在） | {base_sum['valid_citations']} | {enh_sum['valid_citations']} |",
        f"| 引用有效率 | {fmt_rate(base_sum['citation_valid_rate'])} | {fmt_rate(enh_sum['citation_valid_rate'])} |",
        f"| 机械可核验通过题数（5题） | {base_sum['verifiable_count']}/5 ({fmt_rate(base_sum['verifiable_rate'])}) | {enh_sum['verifiable_count']}/5 ({fmt_rate(enh_sum['verifiable_rate'])}) |",
        "",
        "## 二、逐题明细对比",
        "",
        "| 题号 | 题型 | 基线引用有效 | 改进后引用有效 | 基线通过 | 改进后通过 |",
        "|---|---|---|---|---|---|",
    ]
    for b, e in zip(base_rows, enh_rows):
        lines.append(
            f"| {b['id']} | {b['type']} | {b['citation_valid']}/{b['citation_total']} | "
            f"{e['citation_valid']}/{e['citation_total']} | "
            f"{'✅' if b['verifiable'] else '❌'} | {'✅' if e['verifiable'] else '❌'} |"
        )

    lines.append("")
    lines.append("## 三、5 组完整问答记录")
    for b, e in zip(base_rows, enh_rows):
        lines.extend(
            [
                "",
                f"### {b['id']}（{b['type']}）：{b['question']}",
                f"- 检索命中页码：{e['retrieved_pages']}",
                "",
                "**改进前（基线）**：",
                b["answer"],
                "",
                "**改进后（强化）**：",
                e["answer"],
            ]
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = out_path.with_suffix(".json")
    json_path.write_text(
        json.dumps({"baseline": base_rows, "enhanced": enh_rows, "summary": {"baseline": base_sum, "enhanced": enh_sum}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n对比完成！报告已保存到: {out_path}")
    print(f"基线可核验通过: {base_sum['verifiable_count']}/5 | 改进后可核验通过: {enh_sum['verifiable_count']}/5")


if __name__ == "__main__":
    main()
