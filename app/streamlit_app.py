"""
AI agent UI.

Upload a PDF -> the custom layout model chunks it -> chunks are embedded with
Cohere -> stored in Weaviate. Then ask questions and get grounded answers.

Run:
    streamlit run app/streamlit_app.py
"""
import os
import sys
import tempfile

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG
from src.pipeline import ingest_pdf
from src.layout_model import LayoutModel
from src import factory

st.set_page_config(page_title="PDF Layout RAG Agent", page_icon="📄", layout="wide")


# ---- cached heavy resources ----
@st.cache_resource(show_spinner="Loading layout model…")
def get_model():
    return LayoutModel()


@st.cache_resource(show_spinner=False)
def get_embedder():
    return factory.get_embedder()


def get_store():
    # a fresh connected store per action; closed by caller
    return factory.get_store()


st.title("📄 PDF Layout-Aware RAG Agent")
st.caption("Custom layout model → layout chunks → embeddings → vector DB → answers")
st.caption(f"Mode: {factory.mode_label()}")

# credential check up front
try:
    CFG.validate(need_weaviate=True, need_cohere=True)
except EnvironmentError as e:
    st.error(str(e))
    st.stop()

if CFG.offline_mode:
    from src.offline import enforce_offline
    enforce_offline()

with st.sidebar:
    st.header("Upload & ingest")
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
    recreate = st.checkbox("Reset collection before ingest", value=False)
    if uploaded and st.button("Ingest PDF", type="primary"):
        # save upload under its real name in a temp dir (Windows-safe: no os.replace)
        upload_dir = os.path.join(tempfile.gettempdir(), "pdf_rag_uploads")
        os.makedirs(upload_dir, exist_ok=True)
        target = os.path.join(upload_dir, uploaded.name)
        with open(target, "wb") as f:
            f.write(uploaded.getbuffer())

        store = get_store()
        try:
            with st.spinner("Detecting layout, chunking, embedding, storing…"):
                summary = ingest_pdf(
                    target, store, model=get_model(),
                    embedder=get_embedder(), recreate=recreate,
                )
            st.success(f"Stored {summary['stored']} chunks "
                       f"from {summary['chunks']} sections.")
            st.session_state["last_doc"] = uploaded.name
            with st.expander("Detected sections"):
                for s in summary.get("sections", []):
                    st.write(f"• {s}")
        finally:
            store.close()

    st.divider()
    restrict = st.checkbox("Answer only from last uploaded PDF", value=True)

st.subheader("Ask a question")
question = st.text_input("Your question about the document")

if question:
    doc_filter = st.session_state.get("last_doc") if restrict else None
    store = get_store()
    try:
        agent = factory.get_agent(store)
        with st.spinner("Retrieving and generating…"):
            result = agent.answer(question, doc_name=doc_filter)
        st.markdown("### Answer")
        st.write(result["answer"])
        st.markdown("### Sources")
        for i, s in enumerate(result["sources"], 1):
            with st.expander(
                f"[{i}] {s['section_title']} — p.{s['page']} "
                f"({s['doc_name']}, dist={s['distance']:.3f})"
            ):
                st.write(s["text"])
    finally:
        store.close()