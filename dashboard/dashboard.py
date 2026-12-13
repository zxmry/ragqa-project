"""
Streamlit UI: upload documents, ask questions, and view usage analytics.
Talks to the FastAPI backend over HTTP; run the API separately first.
"""
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")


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


summary = api("GET", "/analytics/summary").json()
docs = api("GET", "/documents").json()

# ---------------- Sidebar: documents ----------------
with st.sidebar:
    st.header("Documents")
    if not summary["llm_configured"]:
        st.warning("No ANTHROPIC_API_KEY set: search works, but answers need a key.", icon="🔑")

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

    st.divider()
    if not docs:
        st.caption("No documents yet. Upload one, or load the samples.")
    for d in docs:
        col_name, col_del = st.columns([5, 1])
        col_name.markdown(f"**{d['filename']}**  \n{d['num_chunks']} chunks")
        if col_del.button("🗑", key=f"del-{d['id']}", help=f"Delete {d['filename']}"):
            api("DELETE", f"/documents/{d['id']}")
            st.rerun()

st.title("📄 RAG Document Q&A")
tab_chat, tab_analytics = st.tabs(["Ask", "Analytics"])

# ---------------- Ask ----------------
with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []

    if not st.session_state.history:
        st.caption(
            "Ask a question about your documents. With the sample documents loaded, try: "
            "*How long do I have to return a tent I already used?* or "
            "*Can store employees work remotely?*"
        )

    def show_answer(data):
        st.markdown(data["answer"])
        if data.get("flagged_suspicious"):
            st.warning("This question matched a known prompt-injection pattern and was flagged in the logs.")
        if data.get("citations"):
            with st.expander(f"Citations ({len(data['citations'])})"):
                for c in data["citations"]:
                    st.markdown(f"**{c['source']}**")
                    st.markdown(f"> {c['quote']}")
        if data.get("passages"):
            with st.expander("Retrieved passages"):
                for p in data["passages"]:
                    st.markdown(f"**{p['source']}** · relevance {p['score']:.2f}")
                    st.text(p["text"])
        st.caption(
            f"Searched: {', '.join(data['sources']) or 'none'} · "
            f"{data['num_chunks_retrieved']} chunks · {data['latency_ms']:.0f} ms"
        )

    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            show_answer(turn["data"])

    if question := st.chat_input("Ask about your documents"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching and generating an answer..."):
                resp = api("POST", "/query", json={"question": question})
            if resp.status_code == 200:
                data = resp.json()
                show_answer(data)
                st.session_state.history.append({"question": question, "data": data})
            else:
                st.error(error_text(resp))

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
        left.line_chart(df.set_index("created_at")["latency_ms"])
        right.subheader("Retrieval relevance")
        right.line_chart(df.set_index("created_at")["avg_retrieval_score"])
        st.subheader("Recent queries")
        st.dataframe(
            df[["created_at", "question", "answer", "latency_ms", "avg_retrieval_score",
                "input_tokens", "output_tokens", "flagged_suspicious", "error"]],
            width="stretch", hide_index=True,
        )
