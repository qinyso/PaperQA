"""PaperQA — 个人论文知识库（聊天 + 论文原文预览面板）。

侧边栏：论文库管理（批量上传/列表/删除/范围切换）+ 会话历史；
左栏：流式聊天（思考过程 + 论文级引用，引用可点击定位）；
右栏：论文原文预览面板（引用点击后自动定位到对应页，可滚动浏览全文）。

界面层改进（代码改进⑤，仅改 app.py 与 .streamlit/config.toml）：
- ⚖️ 对比问答模式：同一问题分别对两篇论文检索作答，左右并排展示；
- 📋 批量提问：一次输入多个问题（每行一个），批量跑出结果；
- 📥 结果导出：把问答与引用导出为 Markdown 文本 / CSV 表格。
"""
import csv
import hashlib
import io
import re
import tempfile
import time
from pathlib import Path

import pymupdf as fitz
import streamlit as st
import streamlit.components.v1 as components

from paperqa import history as history_store
from paperqa.config import Settings
from paperqa.library import STATIC_PAPERS_DIR
from paperqa.pipeline import Pipeline

st.set_page_config(
    page_title="PaperQA · 个人论文知识库",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_FILES = 10
MAX_TOTAL_MB = 200
STATIC_PAPERS_URL = "app/static/papers"  # Streamlit 静态服务挂载在 /app/static/
EXPORT_SNIPPET_CHARS = 300  # 导出引用原文时的截断长度


# ---------------- 界面改进⑤：导出辅助（纯函数，便于单独测试）----------------

def _citation_label(c: dict) -> str:
    """引用的一句话标签：《标题》第X页 / 片段N。"""
    return f"《{c.get('title', '未知论文')}》第{c.get('page', '?')}页 / 片段{c.get('chunk_id', '?')}"


def _citation_full_text(c: dict) -> str:
    """引用标签 + 原文片段（截断），用于文本/表格导出。"""
    snippet = " ".join((c.get("text") or "").split())
    if len(snippet) > EXPORT_SNIPPET_CHARS:
        snippet = snippet[:EXPORT_SNIPPET_CHARS] + "…"
    return f"{_citation_label(c)}：{snippet}"


def _export_rows(messages: list[dict], batch_results: list[dict]) -> list[dict]:
    """把会话消息与批量结果摊平成统一的行结构（CSV 与计数复用）。"""
    rows: list[dict] = []
    last_question = ""
    for msg in messages:
        if msg.get("role") == "user":
            last_question = msg.get("content", "")
        elif msg.get("compare"):
            for item in msg["compare"]:
                sources = item.get("sources", []) or []
                rows.append({
                    "来源": "对比问答",
                    "问题": last_question,
                    "论文": item.get("title", ""),
                    "意图": item.get("intent", ""),
                    "回答": item.get("content", ""),
                    "引用来源": "；".join(_citation_label(c) for c in sources),
                    "引用页码": ",".join(str(c.get("page", "?")) for c in sources),
                    "引用原文": "\n".join(_citation_full_text(c) for c in sources),
                })
        elif msg.get("role") == "assistant":
            sources = msg.get("sources", []) or []
            papers = sorted({c.get("title", "") for c in sources if c.get("title")})
            rows.append({
                "来源": "对话问答",
                "问题": last_question,
                "论文": "；".join(papers) if papers else "全库",
                "意图": msg.get("intent", ""),
                "回答": msg.get("content", ""),
                "引用来源": "；".join(_citation_label(c) for c in sources),
                "引用页码": ",".join(str(c.get("page", "?")) for c in sources),
                "引用原文": "\n".join(_citation_full_text(c) for c in sources),
            })
    for br in batch_results:
        q = br.get("question", "")
        if br.get("error"):
            rows.append({
                "来源": "批量提问", "问题": q, "论文": "", "意图": "",
                "回答": f"[调用失败] {br['error']}",
                "引用来源": "", "引用页码": "", "引用原文": "",
            })
            continue
        for ans in br.get("answers", []) or []:
            sources = ans.get("sources", []) or []
            rows.append({
                "来源": "批量提问",
                "问题": q,
                "论文": ans.get("paper", ""),
                "意图": ans.get("intent", ""),
                "回答": ans.get("answer", ""),
                "引用来源": "；".join(_citation_label(c) for c in sources),
                "引用页码": ",".join(str(c.get("page", "?")) for c in sources),
                "引用原文": "\n".join(_citation_full_text(c) for c in sources),
            })
    return rows


def _build_export_csv(messages: list[dict], batch_results: list[dict]) -> bytes:
    """导出为 CSV 字节流（utf-8-sig 带 BOM，Excel 打开中文不乱码）。"""
    columns = ["来源", "问题", "论文", "意图", "回答", "引用来源", "引用页码", "引用原文"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in _export_rows(messages, batch_results):
        writer.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


def _build_batch_csv(batch_results: list[dict]) -> bytes:
    """仅导出批量提问结果。"""
    return _build_export_csv([], batch_results)


def _build_export_text(messages: list[dict], batch_results: list[dict]) -> str:
    """导出为 Markdown 文本：按问题分组，附回答与引用原文。"""
    lines = ["# PaperQA 问答与引用导出", "", f"导出时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    if not messages and not batch_results:
        lines.append("（暂无问答记录）")
    last_question = ""
    q_no = 0
    for msg in messages:
        if msg.get("role") == "user":
            last_question = msg.get("content", "")
        elif msg.get("compare"):
            q_no += 1
            lines += [f"## Q{q_no}. {last_question}", "", "> ⚖️ 对比问答模式（同一问题分别对两篇论文作答）", ""]
            for item in msg["compare"]:
                lines += [f"### 📄 《{item.get('title', '')}》", "", item.get("content", ""), "", "**引用来源：**", ""]
                for c in item.get("sources", []) or []:
                    lines.append(f"- {_citation_full_text(c)}")
                lines.append("")
        elif msg.get("role") == "assistant":
            q_no += 1
            lines += [f"## Q{q_no}. {last_question}", "", msg.get("content", ""), "", "**引用来源：**", ""]
            for c in msg.get("sources", []) or []:
                lines.append(f"- {_citation_full_text(c)}")
            lines.append("")
    if batch_results:
        lines += ["---", "", "# 📋 批量提问结果", ""]
        for i, br in enumerate(batch_results, 1):
            lines += [f"## B{i}. {br.get('question', '')}", ""]
            if br.get("error"):
                lines += [f"[调用失败] {br['error']}", ""]
                continue
            for ans in br.get("answers", []) or []:
                lines += [f"### 📄 《{ans.get('paper', '')}》", "", ans.get("answer", ""), "", "**引用来源：**", ""]
                for c in ans.get("sources", []) or []:
                    lines.append(f"- {_citation_full_text(c)}")
                lines.append("")
    return "\n".join(lines)

# ---------------- 会话状态与历史（token 标识，URL ?t= 可恢复/分享）----------------
if "token" not in st.session_state:
    qp_token = dict(st.query_params).get("t")
    st.session_state.token = qp_token if history_store.valid_token(qp_token) else history_store.new_token()
    conv = history_store.load_conversation(st.session_state.token)
    if conv:
        st.session_state.messages = conv.get("messages", [])
        st.session_state.scope = conv.get("scope")
    else:
        st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None
if "scope" not in st.session_state:
    st.session_state.scope = None  # None=全库；paper_id=单篇
if "upload_key" not in st.session_state:
    st.session_state.upload_key = "up_0"  # 换 key 即清空上传区
if "preview" not in st.session_state:
    st.session_state.preview = None  # {"paper_id", "page"} | None
if "compare_mode" not in st.session_state:
    st.session_state.compare_mode = False  # ⚖️ 对比问答模式开关
if "batch_results" not in st.session_state:
    st.session_state.batch_results = []  # 📋 批量提问结果

# URL 同步：只保留会话 token；清理历史遗留的 paper/page 参数（预览仅由页内 📍 按钮触发）
qp = dict(st.query_params)
if qp.get("t") != st.session_state.token or "paper" in qp or "page" in qp:
    st.query_params.clear()
    st.query_params["t"] = st.session_state.token


def _persist() -> None:
    """当前会话写入历史文件（空会话不落盘）。"""
    if st.session_state.get("messages"):
        history_store.save_conversation(
            st.session_state.token, st.session_state.messages, st.session_state.get("scope")
        )


# ---------------- 侧边栏：论文库管理 ----------------
with st.sidebar:
    st.title("📚 PaperQA")
    st.caption("个人论文知识库：多论文入库，跨论文提问，回答带论文级引用")

    try:
        pipeline = Pipeline(Settings())
    except Exception as e:
        st.error(f"初始化失败（请确认 Qdrant 已启动：{Settings().qdrant_url}）\n\n{type(e).__name__}: {str(e)[:200]}")
        st.stop()

    papers = pipeline.list_papers()
    paper_ids = [p.paper_id for p in papers]

    # 上传结果一次性提示
    flash_result = st.session_state.pop("last_upload_result", None)
    if flash_result:
        st.success(flash_result)
    flash_fail = st.session_state.pop("last_upload_fail", None)
    if flash_fail:
        st.error("以下文件入库失败：\n" + "\n".join(flash_fail))

    uploaded_files = st.file_uploader(
        "批量上传论文 PDF（加入知识库）",
        type=["pdf"],
        accept_multiple_files=True,
        key=st.session_state.upload_key,
        help=f"一次最多 {MAX_FILES} 个文件，总计不超过 {MAX_TOTAL_MB}MB；同名论文重传自动覆盖更新",
    )
    if uploaded_files:
        total_mb = sum(f.size for f in uploaded_files) / 1024 / 1024
        if len(uploaded_files) > MAX_FILES:
            st.error(f"一次最多上传 {MAX_FILES} 个文件，当前选择了 {len(uploaded_files)} 个")
        elif total_mb > MAX_TOTAL_MB:
            st.error(f"所选文件总计 {total_mb:.0f}MB，超过 {MAX_TOTAL_MB}MB 上限")
        else:
            # 去掉界面层 MD5 预筛选：所有文件都交入库函数判定（未变化→跳过且补建 PDF 存档）
            to_index = list(uploaded_files)

            if to_index:
                ok, updated, fail, last_paper_id, unchanged = 0, 0, [], None, 0
                progress = st.progress(0.0, text="准备入库…")
                for i, f in enumerate(to_index):
                    progress.progress(i / len(to_index), text=f"({i + 1}/{len(to_index)}) {f.name}")
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp.write(f.getbuffer())
                        tmp_path = tmp.name
                    try:
                        info = pipeline.index_paper(tmp_path, filename=f.name)  # 传原始文件名
                        if info.get("skipped"):
                            unchanged += 1  # 库层判定：同标题同 MD5，跳过向量化
                        else:
                            ok += 1
                            if info.get("existed"):
                                updated += 1  # 覆盖更新（同题不同版本 / 同名内容变化）
                            last_paper_id = info["paper_id"]
                    except Exception as e:
                        fail.append(f"{f.name}: {type(e).__name__} {str(e)[:80]}")
                    finally:
                        Path(tmp_path).unlink(missing_ok=True)
                done_text = f"入库完成：新入库 {ok - updated} / 覆盖更新 {updated} / 内容未变化 {unchanged} / 失败 {len(fail)}"
                progress.progress(1.0, text=done_text)
                # 结果转为一次性提示，并更换上传区 key → 清空已选文件
                st.session_state.last_upload_result = done_text
                st.session_state.last_upload_fail = fail
                st.session_state.upload_key = f"up_{time.time()}"
                if ok > 0:
                    st.session_state.messages = []  # 语料变更，清空旧对话
                    st.session_state.batch_results = []
                    st.session_state.preview = None
                    if ok == 1 and last_paper_id:
                        st.session_state.scope = last_paper_id  # 单篇 → 聚焦该篇
                    elif ok > 1:
                        st.session_state.scope = None  # 多篇 → 全库
                st.rerun()
            elif unchanged:
                st.session_state.last_upload_result = f"所选 {unchanged} 个文件与知识库内容一致，未重复入库"
                st.session_state.upload_key = f"up_{time.time()}"
                st.rerun()

    # 检索范围
    labels = ["🌍 全库检索"] + [f"📄 {p.title[:36]}" for p in papers]
    ids = [None] + paper_ids
    current = st.session_state.scope
    idx = ids.index(current) if current in ids else 0
    choice = st.radio("检索范围", labels, index=idx, label_visibility="collapsed")
    new_scope = ids[labels.index(choice)]
    if new_scope != st.session_state.scope:
        st.session_state.scope = new_scope
        _persist()

    # ⚖️ 界面改进⑤-1：对比问答模式（同一问题分别检索两篇论文并排作答）
    st.divider()
    st.markdown("**⚖️ 对比问答模式**")
    compare_available = len(papers) >= 2
    compare_mode = st.toggle(
        "开启对比问答",
        key="compare_mode",
        disabled=not compare_available,
        help="打开后忽略上方「检索范围」，同一个问题分别在所选两篇论文中检索作答，左右并排展示",
    )
    compare_ids: list[str] = []
    compare_titles = {p.paper_id: p.title for p in papers}
    if not compare_available:
        compare_mode = False
        st.caption("知识库至少需要 2 篇论文才能开启对比")
    if compare_mode:
        for ckey, default_idx in (("compare_a", 0), ("compare_b", 1)):
            if st.session_state.get(ckey) not in paper_ids:
                st.session_state[ckey] = paper_ids[default_idx]
        _cmp_labels = {pid: compare_titles.get(pid, pid)[:32] for pid in paper_ids}
        compare_ids = [
            st.selectbox("论文 A", paper_ids, key="compare_a", format_func=lambda pid: _cmp_labels.get(pid, pid)),
            st.selectbox("论文 B", paper_ids, key="compare_b", format_func=lambda pid: _cmp_labels.get(pid, pid)),
        ]
        if compare_ids[0] == compare_ids[1]:
            st.warning("论文 A 与 B 相同：请选择两篇不同论文，否则将按普通模式作答")
    compare_active = bool(compare_mode) and len(compare_ids) == 2 and compare_ids[0] != compare_ids[1]

    # 论文列表 + 删除
    st.markdown(f"**知识库**（{len(papers)} 篇）")
    for p in papers:
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"📄 {p.title[:34]}")
        c1.caption(f"{p.pages}页 / {p.chunks}片段")
        if c2.button("删", key=f"del::{p.paper_id}"):
            pipeline.delete_paper(p.paper_id)
            if st.session_state.scope == p.paper_id:
                st.session_state.scope = None
            st.session_state.messages = []
            st.session_state.batch_results = []
            st.session_state.preview = None
            st.rerun()

    st.divider()
    if st.button("🆕 新对话", use_container_width=True):
        st.session_state.token = history_store.new_token()
        st.session_state.messages = []
        st.session_state.batch_results = []
        st.session_state.scope = None
        st.session_state.preview = None
        st.query_params["t"] = st.session_state.token
        st.rerun()
    convs = history_store.list_conversations()
    if convs:
        conv_labels = [f"💬 {c['title'][:28]} · {c['updated_at'][5:16]}" for c in convs]
        sel = st.selectbox("历史会话", conv_labels, index=None, placeholder="切换到历史会话…")
        if sel is not None:
            token_sel = convs[conv_labels.index(sel)]["token"]
            conv = history_store.load_conversation(token_sel) or {"messages": [], "scope": None}
            st.session_state.token = token_sel
            st.session_state.messages = conv.get("messages", [])
            st.session_state.batch_results = []
            st.session_state.scope = conv.get("scope")
            st.session_state.preview = None
            st.query_params["t"] = token_sel
            st.rerun()

    # 📥 界面改进⑤-3：结果导出（当前会话问答 + 引用，文本 / 表格两种格式）
    st.divider()
    st.markdown("**📥 结果导出**")
    _messages = st.session_state.messages
    _batch = st.session_state.batch_results
    _has_export = bool(_messages or _batch)
    if _has_export:
        _rows_n = len(_export_rows(_messages, _batch))
        st.caption(f"可导出 {_rows_n} 条记录（回答 + 引用来源/页码/原文）")
    else:
        st.caption("暂无问答记录，提问或批量提问后可导出")
    _stamp = time.strftime("%Y%m%d_%H%M%S")
    st.download_button(
        "⬇ 导出文本（Markdown）",
        data=_build_export_text(_messages, _batch).encode("utf-8"),
        file_name=f"paperqa_qa_{_stamp}.md",
        mime="text/markdown",
        disabled=not _has_export,
        use_container_width=True,
        key="dl_text",
    )
    st.download_button(
        "⬇ 导出表格（CSV）",
        data=_build_export_csv(_messages, _batch),
        file_name=f"paperqa_qa_{_stamp}.csv",
        mime="text/csv",
        disabled=not _has_export,
        use_container_width=True,
        key="dl_csv",
    )
    if _batch:
        st.download_button(
            "⬇ 仅导出批量结果（CSV）",
            data=_build_batch_csv(_batch),
            file_name=f"paperqa_batch_{_stamp}.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_batch",
        )

    st.divider()
    st.caption(f"模型：`{Settings().llm_model}`")
    st.caption("回答基于检索到的论文原文并附引用；点击引用可定位原文预览。")

# ---------------- 主区：聊天（左） + 论文预览（右） ----------------
pv = st.session_state.get("preview")
if pv:
    chat_col, preview_col = st.columns([0.6, 0.4])
else:
    chat_col = st.container()
    preview_col = None

with chat_col:
    scope = st.session_state.scope
    scope_label = "🌍 全库" if scope is None else next(
        (f"📄 {p.title[:36]}" for p in papers if p.paper_id == scope), "未知论文"
    )
    if compare_active:
        _ta = compare_titles.get(compare_ids[0], compare_ids[0])[:32]
        _tb = compare_titles.get(compare_ids[1], compare_ids[1])[:32]
        st.caption(f"⚖️ 对比问答模式：《{_ta}》 vs 《{_tb}》 · 同一问题将分别检索两篇论文并排作答")
    else:
        st.caption(f"检索范围：{scope_label} · 提问会自动改写并检索相关原文，回答附论文级引用")

user_input = st.chat_input(
    "输入问题，将分别对两篇论文检索并排对比" if compare_active else "针对知识库提问，例如：哪篇论文是对知识追踪的改进？",
    disabled=len(papers) == 0,
)

with chat_col:
    # 历史消息
    for mi, msg in enumerate(st.session_state.messages):
        with chat_col.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "🤖"):
            if msg.get("compare"):
                # ⚖️ 对比问答结果：两篇论文作答左右并排
                st.caption("⚖️ 对比问答模式 · 同一问题分别对两篇论文作答")
                cmp_col_a, cmp_col_b = st.columns(2)
                for col, item in zip((cmp_col_a, cmp_col_b), msg.get("compare", [])):
                    with col:
                        st.markdown(f"**📄 《{item.get('title', '')}》**")
                        if item.get("intent"):
                            st.caption("🧭 已按分析模式作答（允许有据推断）" if item["intent"] == "analytical" else "📎 提取模式 · 严格摘抄")
                        st.markdown(item.get("content", ""))
                        if item.get("sources"):
                            with st.expander(f"📎 引用来源（{len(item['sources'])} 条）", expanded=False):
                                for si, c in enumerate(item["sources"]):
                                    cc1, cc2 = st.columns([5, 1])
                                    cc1.markdown(f"**[《{c['title']}》 第{c['page']}页 / 片段{c['chunk_id']}]**")
                                    cc1.text(c["text"][:300])
                                    if cc2.button("📍", key=f"loc_cmp::{mi}::{item.get('paper_id', '')}::{si}", help="定位到原文"):
                                        st.session_state.preview = {"paper_id": c["paper_id"], "page": c["page"], "title": c["title"]}
                                        st.rerun()
                continue
            if msg.get("reasoning"):
                with st.status("💭 深度思考", expanded=False):
                    st.markdown(msg["reasoning"])
            if msg.get("intent"):
                st.caption("🧭 已按分析模式作答（允许有据推断）" if msg["intent"] == "analytical" else "📎 提取模式 · 严格摘抄")
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 引用来源（点击 📍 在右侧预览原文）"):
                    for si, c in enumerate(msg["sources"]):
                        cc1, cc2 = st.columns([5, 1])
                        cc1.markdown(f"**[《{c['title']}》 第{c['page']}页 / 片段{c['chunk_id']}]**")
                        cc1.text(c["text"][:300])
                        if cc2.button("📍", key=f"loc::{mi}::{si}", help="定位到原文"):
                            st.session_state.preview = {"paper_id": c["paper_id"], "page": c["page"], "title": c["title"]}
                            st.rerun()

    # 空状态欢迎 + 示例问题
    if not st.session_state.messages:
        with chat_col.chat_message("assistant", avatar="🤖"):
            st.markdown(
                f"你好！知识库现有 **{len(papers)} 篇论文**。\n\n"
                "直接提问——可以问单篇内容，也可以问「哪篇论文做了 X」这类跨论文问题；"
                "回答基于检索到的原文并附引用，点击引用可定位到论文原文预览。"
            )
        st.markdown("##### 试试这些问题")
        suggestions = [
            "哪篇论文是对知识追踪的改进？",
            "这篇论文的核心贡献是什么？",
            "各篇论文分别用了什么方法？",
            "这些研究有哪些共同的局限性？",
        ]
        cols = (st.columns(2), st.columns(2))
        for col, q in zip((cols[0][0], cols[0][1], cols[1][0], cols[1][1]), suggestions):
            if col.button(q, key=f"sug::{q}", use_container_width=True):
                st.session_state.pending = q
                st.rerun()

# 📋 界面改进⑤-2：批量提问（一次输入多个问题，批量跑出结果）
with chat_col:
    with st.expander("📋 批量提问（一次输入多个问题）", expanded=bool(st.session_state.batch_results)):
        st.caption("每行一个问题和，点击「开始批量提问」后按当前模式逐题运行（普通模式用上方检索范围，对比模式对所选两篇论文各答一次）。")
        batch_text = st.text_area(
            "问题列表（每行一个）",
            height=110,
            key="batch_input",
            placeholder="例如：\n这篇论文的核心贡献是什么？\n各个方法用了哪些数据集？\n这些研究有哪些共同的局限性？",
            label_visibility="collapsed",
        )
        bcol1, bcol2, _ = st.columns([1.2, 1, 1.6])
        run_batch = bcol1.button(
            "▶ 开始批量提问", key="batch_run", use_container_width=True, disabled=len(papers) == 0
        )
        if bcol2.button(
            "🗑 清空结果", key="batch_clear", use_container_width=True, disabled=not st.session_state.batch_results
        ):
            st.session_state.batch_results = []
            st.rerun()
        if compare_active:
            _bta = compare_titles.get(compare_ids[0], compare_ids[0])[:20]
            _btb = compare_titles.get(compare_ids[1], compare_ids[1])[:20]
            batch_mode_hint = f"⚖️ 对比模式：将分别对《{_bta}》与《{_btb}》作答"
        else:
            batch_mode_hint = f"检索范围：{scope_label}"
        st.caption(f"当前{batch_mode_hint}")
        if run_batch:
            questions = [q.strip() for q in batch_text.splitlines() if q.strip()]
            if not questions:
                st.warning("请至少输入一个问题（每行一个）")
            else:
                batch_results = []
                prog = st.progress(0.0, text="准备批量提问…")
                for qi, q in enumerate(questions):
                    prog.progress(qi / len(questions), text=f"({qi + 1}/{len(questions)}) {q[:40]}")
                    try:
                        if compare_active:
                            answers = []
                            for pid in compare_ids:
                                res = pipeline.ask(q, top_k=4, paper_id=pid)
                                answers.append({
                                    "paper_id": pid, "paper": compare_titles.get(pid, pid),
                                    "answer": res["answer"], "sources": res["sources"], "intent": res["intent"],
                                })
                            batch_results.append({"question": q, "mode": "对比", "answers": answers})
                        else:
                            res = pipeline.ask(q, top_k=4, paper_id=scope)
                            paper_label = "全库" if scope is None else next(
                                (p.title for p in papers if p.paper_id == scope), scope
                            )
                            batch_results.append({
                                "question": q, "mode": "单问",
                                "answers": [{
                                    "paper_id": scope, "paper": paper_label,
                                    "answer": res["answer"], "sources": res["sources"], "intent": res["intent"],
                                }],
                            })
                    except Exception as e:
                        batch_results.append({"question": q, "error": f"{type(e).__name__}: {str(e)[:200]}"})
                prog.progress(1.0, text=f"批量提问完成：共 {len(questions)} 题")
                st.session_state.batch_results = batch_results
                st.rerun()
        if st.session_state.batch_results:
            st.markdown(f"**批量结果（{len(st.session_state.batch_results)} 题）**")
            for ri, br in enumerate(st.session_state.batch_results):
                with st.container(border=True):
                    st.markdown(f"**Q{ri + 1}. {br.get('question', '')}**")
                    if br.get("error"):
                        st.error(f"调用失败：{br['error']}")
                        continue
                    for ans in br.get("answers", []) or []:
                        if br.get("mode") == "对比":
                            st.markdown(f"**📄 《{ans.get('paper', '')}》**")
                        st.markdown(ans.get("answer", ""))
                        srcs = ans.get("sources", []) or []
                        if srcs:
                            st.caption("📎 引用：" + "；".join(_citation_label(c) for c in srcs))

# 预览面板（右栏）：PyMuPDF 渲染成图片，保证显示、不依赖浏览器 PDF 插件
if preview_col is not None and pv:
    with preview_col:
        paper_id, page, title = pv.get("paper_id"), pv.get("page", 1), pv.get("title", "")
        paper = next((pp for pp in papers if pp.paper_id == paper_id), None)
        # 旧会话引用可能指向已合并/删除的条目 → 按标题重映射到现存论文
        if paper is None and title:
            paper = next((pp for pp in papers if pp.title[:24] == title[:24]), None)
            if paper:
                paper_id = paper.paper_id
        pdf_path = STATIC_PAPERS_DIR / f"{paper_id}.pdf"
        st.markdown("##### 📄 论文原文预览")
        if st.button("✕ 关闭预览", use_container_width=True):
            st.session_state.preview = None
            st.rerun()
        if paper is None:
            st.info("该引用对应的论文已从知识库移除，请重新提问获取最新引用。")
        elif not pdf_path.exists():
            st.warning("该论文未存档原始 PDF，重新上传一次即可获得预览。")
        else:
            st.markdown(f"**{paper.title[:60]}**")
            total = paper.pages or 0
            n1, n2, n3 = st.columns([1, 1, 4])
            if n1.button("◀ 上一页", disabled=page <= 1, use_container_width=True):
                st.session_state.preview["page"] = page - 1
                st.rerun()
            if n2.button("下一页 ▶", disabled=bool(total and page >= total), use_container_width=True):
                st.session_state.preview["page"] = page + 1
                st.rerun()
            n3.caption(f"📍 第 {page} / {total or '?'} 页")
            try:
                doc = fitz.open(str(pdf_path))
                idx = min(max(page - 1, 0), len(doc) - 1)
                pix = doc[idx].get_pixmap(dpi=130)
                st.image(pix.tobytes("png"), use_container_width=True)
                doc.close()
            except Exception as e:
                st.error(f"渲染失败：{type(e).__name__}: {str(e)[:150]}")

# 处理输入
prompt = st.session_state.pending or user_input
st.session_state.pending = None
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with chat_col.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)

    if compare_active:
        # ⚖️ 界面改进⑤-1：对比问答 —— 同一问题分别对两篇论文检索作答，左右并排
        with chat_col.chat_message("assistant", avatar="🤖"):
            st.caption("⚖️ 对比问答模式 · 同一问题分别在上方所选两篇论文中作答")
            col_a, col_b = st.columns(2)
            compare_results = []
            for ci, (ccol, pid) in enumerate(zip((col_a, col_b), compare_ids)):
                p_title = compare_titles.get(pid, pid)
                with ccol:
                    st.markdown(f"**📄 《{p_title}》**")
                    content, hits, intent, reasoning = None, [], "extractive", ""
                    try:
                        retrieved = pipeline.retrieve(prompt, top_k=4, paper_id=pid)
                        hits, intent = retrieved.hits, retrieved.intent
                        st.caption("🧭 已按分析模式作答（允许有据推断）" if intent == "analytical" else "📎 提取模式 · 严格摘抄")
                        status = st.status("💭 思考中…", expanded=True)
                        with status:
                            reasoning_ph = st.empty()
                            reasoning_ph.caption("连接模型中…")
                        answer_ph = st.empty()
                        t0 = time.time()
                        rendered_len = 0
                        for kind, delta in pipeline.answer_stream(prompt, hits, intent=intent):
                            if kind == "reasoning":
                                reasoning += delta
                                if len(reasoning) - rendered_len >= 24:
                                    reasoning_ph.markdown(reasoning)
                                    rendered_len = len(reasoning)
                            else:
                                if content is None:
                                    reasoning_ph.markdown(reasoning)
                                    secs = max(1, round(time.time() - t0))
                                    status.update(label=f"💭 已深度思考 {secs} 秒", state="complete", expanded=False)
                                content = (content or "") + delta
                                answer_ph.markdown(content)
                        if content is None:
                            status.update(label="💭 模型未返回内容", state="complete", expanded=True)
                    except Exception as e:
                        st.error(f"调用失败：{type(e).__name__}: {str(e)[:300]}")
                    if content:
                        answer_ph.markdown(content)
                        with st.expander("📎 引用来源（点击 📍 在右侧预览原文）", expanded=True):
                            for si, c in enumerate(hits):
                                cc1, cc2 = st.columns([5, 1])
                                cc1.markdown(f"**[《{c['title']}》 第{c['page']}页 / 片段{c['chunk_id']}]**")
                                cc1.text(c["text"][:300])
                                if cc2.button("📍", key=f"loccmp::{ci}::{si}", help="定位到原文"):
                                    st.session_state.preview = {"paper_id": c["paper_id"], "page": c["page"], "title": c["title"]}
                                    st.rerun()
                        compare_results.append({
                            "paper_id": pid, "title": p_title, "content": content,
                            "sources": hits, "reasoning": reasoning or None, "intent": intent,
                        })
            if compare_results:
                st.session_state.messages.append(
                    {"role": "assistant", "content": "", "compare": compare_results}
                )
                _persist()
                st.rerun()
    else:
        hits, full, reasoning, intent = None, None, "", "extractive"
        with chat_col.chat_message("assistant", avatar="🤖"):
            try:
                retrieved = pipeline.retrieve(prompt, top_k=4, paper_id=scope)
                hits, intent = retrieved.hits, retrieved.intent
                st.caption("🧭 已按分析模式作答（允许有据推断）" if intent == "analytical" else "📎 提取模式 · 严格摘抄")
                status = st.status("💭 思考中…", expanded=True)
                with status:
                    reasoning_ph = st.empty()
                    reasoning_ph.caption("连接模型中…")
                answer_ph = st.empty()

                t0 = time.time()
                rendered_len = 0
                for kind, delta in pipeline.answer_stream(prompt, hits, intent=intent):
                    if kind == "reasoning":
                        reasoning += delta
                        if len(reasoning) - rendered_len >= 24:
                            reasoning_ph.markdown(reasoning)
                            rendered_len = len(reasoning)
                    else:
                        if full is None:
                            reasoning_ph.markdown(reasoning)
                            secs = max(1, round(time.time() - t0))
                            status.update(label=f"💭 已深度思考 {secs} 秒", state="complete", expanded=False)
                        full = (full or "") + delta
                        answer_ph.markdown(full)
                if full is None:
                    status.update(label="💭 模型未返回内容", state="complete", expanded=True)
            except Exception as e:
                st.error(f"调用失败：{type(e).__name__}: {str(e)[:300]}")
            if full:
                answer_ph.markdown(full)  # 引用预览通过下方 📍 按钮页内唤起，避免新标签跳转
                with st.expander("📎 引用来源（点击 📍 在右侧预览原文）", expanded=True):
                    for si, c in enumerate(hits):
                        cc1, cc2 = st.columns([5, 1])
                        cc1.markdown(f"**[《{c['title']}》 第{c['page']}页 / 片段{c['chunk_id']}]**")
                        cc1.text(c["text"][:300])
                        if cc2.button("📍", key=f"locnew::{si}", help="定位到原文"):
                            st.session_state.preview = {"paper_id": c["paper_id"], "page": c["page"], "title": c["title"]}
                            st.rerun()
                st.session_state.messages.append(
                    {
                        "role": "assistant", "content": full, "sources": hits,
                        "reasoning": reasoning or None, "intent": intent,
                    }
                )
                _persist()
                st.rerun()  # 重绘一次，让侧边栏「结果导出」立即包含本轮问答
