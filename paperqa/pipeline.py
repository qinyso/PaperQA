"""端到端编排。

两种模式：
- library=True（默认，论文知识库）：多论文持久化。Qdrant 稠密 + BM25（payload 重建）+ RRF + 重排，
  引用升级到论文级 【《标题》 第X页 / 片段N】；
- library=False（单篇会话模式）：进程内索引，评测与冒烟测试使用。
"""
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

from .chunker import chunk_pages
from .config import Settings
from .embeddings import Embedder
from .llm import LLM
from .library import PaperLibrary
from .library_retriever import LibraryRetriever
from .pdf_parser import parse_pdf
from .prompts import (
    ANALYTICAL_SYSTEM,
    GROUNDED_QA_TEMPLATE,
    GROUNDED_SYSTEM,
    STRICT_ANALYTICAL_SYSTEM,
    STRICT_GROUNDED_QA_TEMPLATE,
    STRICT_GROUNDED_SYSTEM,
)
from .query_rewriter import QueryRewriter
from .reranker import Reranker
from .retriever import BM25Retriever, HybridRetriever

# 引用标签解析正则（与 paperqa/eval.py 保持一致口径）
_CITATION_TAG_RE = re.compile(r"来源\s*[:：]\s*([^\]\n]*)")
_PAGE_NUM_RE = re.compile(r"第?\s*(\d+)\s*页")
_CHUNK_NUM_RE = re.compile(r"片段\s*(-?\d+)")


@dataclass
class Retrieved:
    """检索结果 + 意图路由元信息。

    library 模式下 hits 为 payload 字典（paper_id/title/page/chunk_id/text/...）；
    单篇模式下为 chunk 字典（id/page/text/...）。
    """

    hits: list[dict]
    intent: str  # "extractive"（提取型，严格摘抄） | "analytical"（推理型，允许有据推断）
    queries: list[str]  # 实际使用的查询（首个为原始问题）


class Pipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        library: bool | None = None,
        grounding_enhanced: bool | None = None,
    ):
        self.settings = settings or Settings()
        self.library_mode = self.settings.library_mode if library is None else library
        # 第 5 份改进开关：默认开启；设为 False 或 GROUNDING_ENHANCED=0 即一键回滚至基线
        if grounding_enhanced is None:
            self.grounding_enhanced = os.getenv("GROUNDING_ENHANCED", "1") == "1"
        else:
            self.grounding_enhanced = grounding_enhanced
        self.llm = LLM(self.settings)
        self.chunks: list[dict] = []
        self.retriever: BM25Retriever | HybridRetriever | None = None
        # 查询改写 + 重排（构造不发网络请求，失败在调用时降级）
        self.query_rewriter = QueryRewriter(self.llm) if self.settings.rewrite_enabled else None
        self.reranker = Reranker(self.settings) if (self.settings.rerank_enabled and self.settings.embedding_api_key) else None
        # 知识库
        self.library: PaperLibrary | None = None
        self._library_retriever: LibraryRetriever | None = None
        if self.library_mode:
            self.library = PaperLibrary(self.settings)

    # ---------- 知识库模式 ----------

    def index_paper(self, pdf_path: str, title: str | None = None, filename: str | None = None) -> dict:
        """把一篇论文加入知识库（解析→分块→身份片段→向量化→入库）。

        filename 传原始上传文件名（否则用临时路径名，破坏查重）。
        """
        if not self.library_mode:
            raise RuntimeError("index_paper 仅在知识库模式（LIBRARY_MODE=1）可用")
        meta = self.library.index_paper(pdf_path, title=title, filename=filename)
        self._library_retriever = None  # 库变更后强制重建 BM25 语料
        return {
            "paper_id": meta.paper_id, "title": meta.title, "pages": meta.pages,
            "chunks": meta.chunks, "skipped": meta.skipped, "existed": meta.existed,
        }

    def list_papers(self) -> list:
        if not self.library_mode:
            raise RuntimeError("list_papers 仅在知识库模式可用")
        return self.library.list_papers()

    def indexed_papers(self) -> dict[str, str]:
        """{filename: md5} 查重映射：同名同 hash 跳过；同名不同 hash 覆盖更新。"""
        if not self.library_mode:
            raise RuntimeError("indexed_papers 仅在知识库模式可用")
        return {p.filename: p.md5 for p in self.list_papers()}

    def delete_paper(self, paper_id: str) -> bool:
        if not self.library_mode:
            raise RuntimeError("delete_paper 仅在知识库模式可用")
        ok = self.library.delete_paper(paper_id)
        self._library_retriever = None
        return ok

    def _get_library_retriever(self) -> LibraryRetriever:
        if self._library_retriever is None:
            self._library_retriever = LibraryRetriever(
                self.library.store,
                Embedder(self.settings),
                dense_top_k=self.settings.dense_top_k,
                rrf_k=self.settings.rrf_k,
            )
        return self._library_retriever

    # ---------- 单篇会话模式 ----------

    def index_pdf(self, pdf_path: str, max_tokens: int = 800, overlap_tokens: int = 80) -> int:
        """解析并索引一个 PDF（单篇会话模式），返回片段数量。

        检索模式由 RETRIEVAL_MODE 决定：hybrid（默认）或 bm25；
        hybrid 但未配置 EMBEDDING_API_KEY 时自动降级为 bm25。
        """
        if self.library_mode:
            raise RuntimeError("知识库模式请使用 index_paper()")
        pages = parse_pdf(pdf_path)
        self.chunks = chunk_pages(pages, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        mode = (self.settings.retrieval_mode or "hybrid").strip().lower()
        if mode == "hybrid" and self.settings.embedding_api_key:
            self.retriever = HybridRetriever(
                self.chunks,
                Embedder(self.settings),
                dense_top_k=self.settings.dense_top_k,
                rrf_k=self.settings.rrf_k,
            )
        else:
            self.retriever = BM25Retriever(self.chunks)
        return len(self.chunks)

    # ---------- 检索（两种模式共用编排）----------

    def retrieve(self, question: str, top_k: int = 4, paper_id: str | None = None) -> Retrieved:
        """检索 + 意图路由：改写/分类 → 按意图宽召回 → 重排（各环节失败自动降级）。

        library 模式下 paper_id 非空时范围限定单篇，否则全库检索。
        """
        if not self.library_mode and self.retriever is None:
            raise RuntimeError("尚未索引任何 PDF，请先调用 index_pdf")

        intent, queries = "extractive", [question]
        if self.settings.intent_routing_enabled and self.query_rewriter is not None:
            rr = self.query_rewriter.rewrite(question)
            intent, queries = rr.intent, rr.queries
        effective_top_k = self.settings.analytical_top_k if intent == "analytical" else top_k
        pool = max(effective_top_k, self.settings.rerank_pool)

        if self.library_mode:
            hits = self._get_library_retriever().retrieve_multi(queries, top_k=pool, paper_id=paper_id)
        elif isinstance(self.retriever, HybridRetriever):
            hits = self.retriever.retrieve_multi(queries, top_k=pool)
        elif self.retriever is not None:
            hits = self.retriever.retrieve(question, top_k=pool)
        else:
            raise RuntimeError("检索器未初始化")

        if self.reranker is not None and len(hits) > 1:
            hits = self.reranker.rerank(question, hits, top_n=effective_top_k)
        else:
            hits = hits[:effective_top_k]
        return Retrieved(hits=hits, intent=intent, queries=queries)

    @staticmethod
    def _hit_chunk_id(hit: dict) -> int:
        val = hit.get("chunk_id")
        if val is None:
            val = hit.get("id", 0)
        return int(val)

    @staticmethod
    def _hit_page(hit: dict) -> int:
        return int(hit.get("page", 1))

    @classmethod
    def build_evidence_index(cls, hits: list[dict]) -> str:
        """列出本次检索到的合法证据锚点，约束模型只引用真实存在的页码与片段号。"""
        lines = []
        for idx, h in enumerate(hits, 1):
            page = cls._hit_page(h)
            cid = cls._hit_chunk_id(h)
            if "title" in h:
                fname = f" | 文件: {h['filename']}" if h.get("filename") else ""
                lines.append(f"{idx}. [来源: 《{h['title']}》 第{page}页 / 片段{cid}]{fname}")
            else:
                lines.append(f"{idx}. [来源: 第{page}页 / 片段{cid}]")
        return "\n".join(lines) if lines else "（无可用证据片段）"

    @classmethod
    def build_context(cls, hits: list[dict], enhanced: bool = False) -> str:
        blocks = []
        for h in hits:
            page = cls._hit_page(h)
            cid = cls._hit_chunk_id(h)
            if "title" in h:  # 知识库 hit：论文级引用
                if enhanced:
                    fname = f" | 来源文件: {h['filename']}" if h.get("filename") else ""
                    blocks.append(
                        f"=== 证据锚点: 《{h['title']}》 第{page}页 / 片段{cid}{fname} ===\n{h['text']}"
                    )
                else:
                    blocks.append(f"【《{h['title']}》 第{page}页 / 片段{cid}】\n{h['text']}")
            else:  # 单篇 hit
                if enhanced:
                    blocks.append(f"=== 证据锚点: 第{page}页 / 片段{cid} ===\n{h['text']}")
                else:
                    blocks.append(f"[片段{cid} / 第{page}页] {h['text']}")
        return "\n\n".join(blocks)

    @classmethod
    def parse_and_verify_citations(cls, answer: str, hits: list[dict]) -> dict:
        """解析回答中的引用标注并核验其是否真实存在于本次检索到的 hits 中。"""
        hit_by_pair: dict[tuple[int, int], dict] = {}
        hit_by_page: dict[int, list[dict]] = {}
        for h in hits:
            page = cls._hit_page(h)
            cid = cls._hit_chunk_id(h)
            hit_by_pair[(page, cid)] = h
            hit_by_page.setdefault(page, []).append(h)

        records = []
        cited_pairs: set[tuple[int, int]] = set()
        cited_pages: set[int] = set()

        for m in _CITATION_TAG_RE.finditer(answer or ""):
            raw = m.group(1).strip()
            pages = [int(p) for p in _PAGE_NUM_RE.findall(raw)]
            chunks = [int(c) for c in _CHUNK_NUM_RE.findall(raw)]

            if not pages and not chunks:
                records.append(
                    {
                        "raw": raw,
                        "page": None,
                        "chunk_id": None,
                        "valid": False,
                        "match_type": "unparsed",
                    }
                )
                continue

            # 支持单标签内多组页码/片段（如顿号分隔）
            n = max(len(pages), len(chunks))
            for i in range(n):
                p = pages[i] if i < len(pages) else (pages[-1] if pages else None)
                c = chunks[i] if i < len(chunks) else None
                matched = None
                match_type = "invalid"
                if p is not None and c is not None and (p, c) in hit_by_pair:
                    matched = hit_by_pair[(p, c)]
                    match_type = "exact"
                    cited_pairs.add((p, c))
                    cited_pages.add(p)
                elif p is not None and c is None and p in hit_by_page:
                    matched = hit_by_page[p][0]
                    match_type = "page_only"
                    cited_pages.add(p)
                records.append(
                    {
                        "raw": raw,
                        "page": p,
                        "chunk_id": c,
                        "valid": matched is not None,
                        "match_type": match_type,
                        "matched_title": matched.get("title", "") if matched else "",
                        "matched_filename": matched.get("filename", "") if matched else "",
                    }
                )

        total = len(records)
        valid_count = sum(1 for r in records if r["valid"])
        return {
            "total": total,
            "valid_count": valid_count,
            "valid_rate": (valid_count / total) if total else None,
            "citations": records,
            "cited_pairs": sorted(cited_pairs),
            "cited_pages": sorted(cited_pages),
        }

    @classmethod
    def build_citation_cards(cls, hits: list[dict], answer: str = "") -> list[dict]:
        """构建增强版引用卡片数据：含来源文件、页码、片段、是否被正文引用、一键复制文本。"""
        report = cls.parse_and_verify_citations(answer, hits) if answer else {}
        cited_pairs = set(tuple(x) for x in report.get("cited_pairs", []))
        cited_pages = set(report.get("cited_pages", []))

        cards = []
        for idx, h in enumerate(hits):
            page = cls._hit_page(h)
            cid = cls._hit_chunk_id(h)
            title = h.get("title", "")
            filename = h.get("filename", "")
            text = (h.get("text") or "").strip()
            snippet = text[:260] + ("…" if len(text) > 260 else "")
            cited = (page, cid) in cited_pairs or (not cited_pairs and page in cited_pages)

            if title:
                file_part = f"（{filename}）" if filename else ""
                copy_text = f"[来源: 《{title}》{file_part} 第{page}页 / 片段{cid}]\n{snippet}"
            else:
                file_part = f"《{filename}》 " if filename else ""
                copy_text = f"[来源: {file_part}第{page}页 / 片段{cid}]\n{snippet}"

            cards.append(
                {
                    "rank": idx + 1,
                    "paper_id": h.get("paper_id"),
                    "title": title,
                    "filename": filename,
                    "page": page,
                    "chunk_id": cid,
                    "text": text,
                    "snippet": snippet,
                    "cited": cited,
                    "copy_text": copy_text,
                }
            )

        # 正文实际引用的卡片优先展示，保持组内检索排序
        cards.sort(key=lambda item: (not item["cited"], item["rank"]))
        return cards

    def answer_stream(
        self, question: str, hits: list[dict], intent: str = "extractive", temperature: float = 0.2
    ) -> Iterator[tuple[str, str]]:
        """基于检索结果流式生成，yield (kind, delta)：kind ∈ {"reasoning", "answer"}。

        intent=analytical 时使用分析模式 Prompt（允许有据推断的分级 grounding）。
        grounding_enhanced=True 时启用强化版 Grounded 提示词与可用证据清单；
        设为 False 可一键回滚到原始基线。
        """
        if self.grounding_enhanced:
            system = STRICT_ANALYTICAL_SYSTEM if intent == "analytical" else STRICT_GROUNDED_SYSTEM
            user = STRICT_GROUNDED_QA_TEMPLATE.format(
                evidence_index=self.build_evidence_index(hits),
                context=self.build_context(hits, enhanced=True),
                question=question,
            )
        else:
            system = ANALYTICAL_SYSTEM if intent == "analytical" else GROUNDED_SYSTEM
            user = GROUNDED_QA_TEMPLATE.format(
                context=self.build_context(hits, enhanced=False),
                question=question,
            )
        extra_body = (
            {"thinking": {"type": "enabled", "level": self.settings.answer_thinking_level}}
            if self.settings.answer_thinking_level
            else None
        )
        yield from self.llm.chat_stream(system, user, temperature=temperature, extra_body=extra_body)

    def ask(self, question: str, top_k: int = 4, paper_id: str | None = None) -> dict:
        """一次性问答（冒烟测试与对比实验用），返回 {answer, sources, intent, citation_report, citation_cards}。"""
        r = self.retrieve(question, top_k=top_k, paper_id=paper_id)
        answer = "".join(
            delta for kind, delta in self.answer_stream(question, r.hits, intent=r.intent) if kind == "answer"
        )
        citation_report = self.parse_and_verify_citations(answer, r.hits)
        citation_cards = self.build_citation_cards(r.hits, answer)
        return {
            "answer": answer,
            "sources": r.hits,
            "intent": r.intent,
            "citation_report": citation_report,
            "citation_cards": citation_cards,
        }
