"""
Streamlit UI: upload documents, ask questions, and view usage analytics.
Every answer is "printed" as a receipt listing its sources, tokens and cost.
Talks to the FastAPI backend over HTTP; run the API separately first.
"""
import os
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"

st.set_page_config(page_title="Ask & Receive · RAG Document Q&A", page_icon="🧾", layout="wide")

INK, PAPER = "#1E1E1E", "#FBFAF7"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@400;600;700&display=swap');
html, body, [class*="st-"], button, input, textarea {{ font-family: 'Space Grotesk', sans-serif; }}
.mono, code, [data-testid="stMetricLabel"], [data-testid="stMetricValue"], .stTabs button p {{ font-family: 'JetBrains Mono', monospace !important; }}
[data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
.block-container {{ padding-top: 3.5rem; max-width: 1400px; }}
h1.brand {{ font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 34px; letter-spacing: -0.03em; line-height: 1; margin: 0 0 4px; padding: 0; }}
.label {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; text-transform: uppercase; margin: 6px 0 2px; }}
.stub {{ background: {PAPER}; padding: 12px 14px; margin: 0 6px 14px; box-shadow: 0 2px 6px rgba(0,0,0,.12);
        font-family: 'JetBrains Mono', monospace; font-size: 12px; line-height: 1.6; }}
.stub b {{ font-family: 'Space Grotesk', sans-serif; font-size: 14px; display: block; }}
.st-key-receipt {{ background: {PAPER}; box-shadow: 0 6px 24px rgba(0,0,0,.18); padding: 26px 28px; gap: 10px;
        font-family: 'JetBrains Mono', monospace; font-size: 13px; }}
.st-key-receipt p, .st-key-receipt li {{ font-size: 15px; line-height: 1.55; }}
.rc {{ font-family: 'JetBrains Mono', monospace; font-size: 13px; line-height: 1.6; }}
.rc .center {{ text-align: center; }}
.rc .cut {{ border-top: 1.5px dashed {INK}; margin: 8px 0; }}
.rc .row {{ display: flex; justify-content: space-between; gap: 12px; }}
.rc .total {{ font-weight: 700; font-size: 16px; }}
.rc blockquote {{ margin: 4px 0 8px; padding-left: 10px; border-left: 2px solid {INK}; font-size: 12px; }}
.tally {{ border: 2px solid {INK}; padding: 12px 14px; display: grid; grid-template-columns: 1fr auto; gap: 6px;
         font-family: 'JetBrains Mono', monospace; font-size: 12px; margin-top: 18px; }}
.stButton button, .stFormSubmitButton button, [data-testid="stFileUploader"] section, textarea {{ border-radius: 0 !important; }}
.stFormSubmitButton button {{ background: {INK}; color: {PAPER}; font-weight: 700; height: 52px; border: 0; }}
[data-testid="stForm"] {{ border: 0; padding: 0; }}
textarea {{ border: 2px solid {INK} !important; background: {PAPER} !important; }}
</style>
""", unsafe_allow_html=True)


def api(method, path, **kwargs):
    try:
        return requests.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    except requests.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Start it with `uvicorn app.main:app`.")
        st.stop()


def error_text(resp):
    try:
        return resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text


def upload(name, content):
    resp = api("POST", "/documents/upload", files={"file": (name, content)})
    if resp.status_code == 200:
        st.toast(f"Indexed {name} ({resp.json()['num_chunks']} chunks)")
    else:
        st.error(f"{name}: {error_text(resp)}")


def money(x):
    return f"${x:.5f}"


def row(left, right, bold=False):
    weight = "font-weight:700" if bold else ""
    return f'<div class="row" style="{weight}"><span>{escape(left)}</span><span>{escape(right)}</span></div>'


def chunk_label(source):
    """'returns_and_refunds.md#chunk-1' -> 'returns_and_refunds · chunk 2' (1-based for people)."""
    name, _, n = source.partition("#chunk-")
    return f"{Path(name).stem[:22]} · chunk {int(n) + 1 if n.isdigit() else n}"


def print_receipt(turn):
    data = turn["data"]
    cited = {c["source"] for c in data["citations"]}
    rc = lambda html: st.markdown(f'<div class="rc">{html}</div>', unsafe_allow_html=True)

    rc(f'<div class="center"><b style="font-size:15px">DOCUMENT Q&amp;A</b><br>'
       f'QUERY #{turn["no"]:04d} · {turn["at"]:%d %b %Y %H:%M}</div><div class="cut"></div>'
       f'<b>Q:</b> {escape(turn["question"])}<div class="cut"></div>')
    st.markdown(data["answer"])  # model output: rendered as plain markdown, no raw HTML
    if data["flagged_suspicious"]:
        st.warning("This question matched a prompt-injection pattern and was flagged in the logs.")

    lines = [row(chunk_label(p["source"]), f'{p["score"]:.2f}{" ★" if p["source"] in cited else ""}',
                 bold=p["source"] in cited) for p in data["passages"]]
    lines += [
        row(f'search {data["num_chunks_retrieved"]} chunks', f'{data["latency_ms"]:.0f} ms'),
        row("input", f'{data["input_tokens"]:,} tok'),
        row("output", f'{data["output_tokens"]:,} tok'),
    ]
    quotes = "".join(f'<blockquote>“{escape(c["quote"])}”<br>— {escape(chunk_label(c["source"]))}</blockquote>'
                     for c in data["citations"])
    rc('<div class="cut"></div>' + "".join(lines) + '<div class="cut"></div>'
       + row("TOTAL", money(data["cost_usd"]), bold=True).replace('class="row"', 'class="row total"')
       + (f'<div class="cut"></div><div class="label">Cited ★</div>{quotes}' if quotes else "")
       + '<div class="cut"></div><div class="center" style="font-size:12px">THANK YOU · ★ = CITED IN THE ANSWER'
         '<br>||| || ||| | |||| || | ||| ||</div>')


summary = api("GET", "/analytics/summary").json()
docs = api("GET", "/documents").json()
st.session_state.setdefault("history", [])
history = st.session_state.history

st.markdown('<h1 class="brand">Ask &amp; Receive</h1>', unsafe_allow_html=True)
tab_ask, tab_analytics = st.tabs(["ASK", "ANALYTICS"])

# ---------------- Ask ----------------
with tab_ask:
    left, middle, right = st.columns([3, 4.4, 3.6], gap="large")

    with right:
        if not summary["llm_configured"]:
            st.warning("No ANTHROPIC_API_KEY set: search works, but answers need a key.", icon="🔑")
        with st.form("ask", clear_on_submit=True, border=False):
            st.markdown('<div class="label">New question</div>', unsafe_allow_html=True)
            question = st.text_area("Question", placeholder="What would you like to know?",
                                    label_visibility="collapsed", height=100)
            submitted = st.form_submit_button("Print answer", width="stretch")
        if submitted and question.strip():
            with st.spinner("Searching and printing..."):
                resp = api("POST", "/query", json={"question": question})
            if resp.status_code == 200:
                history.append({"question": question, "data": resp.json(),
                                "no": summary["total_queries"] + 1, "at": datetime.now()})
                st.rerun()  # refresh the tally
            else:
                st.error(error_text(resp))

        st.markdown('<div class="label" style="margin-top:18px">On file</div>', unsafe_allow_html=True)
        if not docs:
            st.caption("Nothing on file yet. Add a document, or load the samples.")
        for d in docs:
            c_name, c_del = st.columns([6, 1], vertical_alignment="center")
            c_name.markdown(f'{escape(d["filename"])} <span class="mono" style="font-size:12px">· {d["num_chunks"]} ch</span>',
                            unsafe_allow_html=True)
            if c_del.button("✕", key=f"del-{d['id']}", help=f"Delete {d['filename']}"):
                api("DELETE", f"/documents/{d['id']}")
                st.rerun()

        with st.popover("+ Add a document", width="stretch"):
            files = st.file_uploader("Upload .txt, .md or .pdf", type=["txt", "md", "pdf"], accept_multiple_files=True)
            if files and st.button("Upload & index", type="primary", width="stretch"):
                with st.spinner("Chunking and embedding..."):
                    for f in files:
                        upload(f.name, f.getvalue())
                st.rerun()
            if SAMPLE_DIR.is_dir() and st.button("Load sample documents", width="stretch"):
                loaded = {d["filename"] for d in docs}
                with st.spinner("Indexing sample documents..."):
                    for path in sorted(SAMPLE_DIR.glob("*.md")):
                        if path.name not in loaded:
                            upload(path.name, path.read_bytes())
                st.rerun()

        st.markdown(f'<div class="tally"><span>ALL-TIME TALLY</span><span style="text-align:right">'
                    f'{summary["total_queries"]} Q</span><span>SPENT</span><span style="text-align:right">'
                    f'${summary["estimated_cost_usd"]:.4f}</span></div>', unsafe_allow_html=True)

    with middle:
        with st.container(key="receipt"):
            if history:
                print_receipt(history[-1])
            else:
                st.markdown(
                    '<div class="rc"><div class="center"><b style="font-size:15px">DOCUMENT Q&amp;A</b><br>'
                    'READY TO PRINT</div><div class="cut"></div>Ask a question on the right and the answer '
                    'prints here, itemised with its sources, tokens and cost.<div class="cut"></div>'
                    'With the samples loaded, try:<br>· How long do I have to return a tent I already used?'
                    '<br>· Can store employees work remotely?<div class="cut"></div>'
                    '<div class="center" style="font-size:12px">||| || ||| | |||| || | ||| ||</div></div>',
                    unsafe_allow_html=True)

    with left:
        st.markdown('<div class="label">Earlier this session</div>', unsafe_allow_html=True)
        if len(history) < 2:
            st.caption("Older receipts pile up here.")
        for i, turn in enumerate(reversed(history[:-1])):
            tilt = (-1.5, 1, -0.5)[i % 3]
            st.markdown(
                f'<div class="stub" style="transform:rotate({tilt}deg)">#{turn["no"]:04d} · {turn["at"]:%H:%M}'
                f'<b>{escape(turn["question"])}</b>TOTAL {money(turn["data"]["cost_usd"])}</div>',
                unsafe_allow_html=True)

# ---------------- Analytics ----------------
with tab_analytics:
    c = st.columns(4)
    c[0].metric("Documents", summary["total_documents"])
    c[1].metric("Chunks indexed", summary["total_chunks_indexed"])
    c[2].metric("Queries", summary["total_queries"])
    c[3].metric("Avg latency", f"{summary['avg_latency_ms']:.0f} ms")
    c = st.columns(4)
    c[0].metric("Avg retrieval relevance", f"{summary['avg_retrieval_relevance']:.2f}",
                help="Mean cosine similarity of retrieved chunks (0 = unrelated, 1 = identical)")
    c[1].metric("Estimated cost", f"${summary['estimated_cost_usd']:.4f}",
                help=f"{summary['total_input_tokens']:,} input + {summary['total_output_tokens']:,} "
                     f"output tokens on {summary['model']}")
    c[2].metric("Flagged queries", summary["flagged_queries"])
    c[3].metric("Failed queries", summary["failed_queries"])

    logs = api("GET", "/analytics/logs", params={"limit": 200}).json()
    if not logs:
        st.info("No queries logged yet.")
    else:
        df = pd.DataFrame(logs)
        df["created_at"] = pd.to_datetime(df["created_at"])
        left, right = st.columns(2)
        left.subheader("Latency (ms)")
        left.line_chart(df.set_index("created_at")["latency_ms"], color=INK)
        right.subheader("Retrieval relevance")
        right.line_chart(df.set_index("created_at")["avg_retrieval_score"], color=INK)
        st.subheader("Recent queries")
        st.dataframe(
            df[["created_at", "question", "answer", "latency_ms", "avg_retrieval_score",
                "input_tokens", "output_tokens", "flagged_suspicious", "error"]],
            width="stretch", hide_index=True,
        )
