"""
Streamlit UI: upload documents, ask questions, and view usage analytics.
Talks to the FastAPI backend over HTTP — run the API separately first.
"""
import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Document Q&A", layout="wide")
st.title("📄 RAG Document Q&A")

tab_chat, tab_upload, tab_analytics = st.tabs(["Ask a Question", "Upload Documents", "Analytics"])

with tab_upload:
    st.subheader("Upload a document")
    uploaded_file = st.file_uploader("Choose a .txt, .md, or .pdf file", type=["txt", "md", "pdf"])
    if uploaded_file and st.button("Upload & Index"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        with st.spinner("Uploading and chunking..."):
            resp = requests.post(f"{API_URL}/documents/upload", files=files)
        if resp.status_code == 200:
            doc = resp.json()
            st.success(f"Indexed '{doc['filename']}' into {doc['num_chunks']} chunks.")
        else:
            st.error(f"Upload failed: {resp.text}")

    st.subheader("Uploaded documents")
    resp = requests.get(f"{API_URL}/documents")
    if resp.status_code == 200 and resp.json():
        st.dataframe(pd.DataFrame(resp.json()), use_container_width=True)
    else:
        st.info("No documents uploaded yet.")

with tab_chat:
    st.subheader("Ask a question about your documents")
    question = st.text_input("Your question")
    if st.button("Ask") and question:
        with st.spinner("Retrieving and generating answer..."):
            resp = requests.post(f"{API_URL}/query", json={"question": question})
        if resp.status_code == 200:
            data = resp.json()
            st.markdown(f"**Answer:** {data['answer']}")
            st.caption(f"Sources: {', '.join(data['sources']) if data['sources'] else 'none'} · "
                       f"Latency: {data['latency_ms']} ms · Chunks used: {data['num_chunks_retrieved']}")
        else:
            st.error(f"Query failed: {resp.text}")

with tab_analytics:
    st.subheader("Usage Analytics")
    resp = requests.get(f"{API_URL}/analytics/summary")
    if resp.status_code == 200:
        summary = resp.json()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Documents", summary["total_documents"])
        c2.metric("Chunks Indexed", summary["total_chunks_indexed"])
        c3.metric("Total Queries", summary["total_queries"])
        c4.metric("Avg Latency (ms)", summary["avg_latency_ms"])
        st.metric("Avg Retrieval Relevance", summary["avg_retrieval_relevance"])

    st.subheader("Recent Queries")
    resp = requests.get(f"{API_URL}/analytics/logs")
    if resp.status_code == 200 and resp.json():
        df = pd.DataFrame(resp.json())
        st.dataframe(df, use_container_width=True)
        st.line_chart(df.set_index("created_at")["latency_ms"])
    else:
        st.info("No queries logged yet.")
