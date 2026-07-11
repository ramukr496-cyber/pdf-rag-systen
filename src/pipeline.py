"""
End-to-end ingest pipeline:

    PDF -> layout model -> layout-aware chunks -> embeddings -> vector store

Works with either the online stack (Cohere + Weaviate) or the offline stack
(sentence-transformers + Chroma). Callers pass in the store and embedder
(see src/factory.py); only the layout model and chunker are shared.

`ingest_pdf` is what both the CLI and the Streamlit app call.
"""
from __future__ import annotations

from .layout_model import LayoutModel
from .chunking import LayoutChunker


def ingest_pdf(pdf_path: str,
               store,
               model: LayoutModel | None = None,
               embedder=None,
               recreate: bool = False) -> dict:
    """Chunk one PDF and load it into the vector store. Returns a summary dict."""
    model = model or LayoutModel()
    if embedder is None:
        # default to online embedder only if not provided
        from .embeddings import CohereEmbedder
        embedder = CohereEmbedder()

    chunker = LayoutChunker(model=model)
    chunks = chunker.chunk_pdf(pdf_path)
    if not chunks:
        return {"pdf": pdf_path, "chunks": 0, "stored": 0}

    texts = [c.text for c in chunks]
    vectors = embedder.embed_documents(texts)
    props = [c.to_properties() for c in chunks]

    store.ensure_collection(recreate=recreate)
    stored = store.add(props, vectors)

    sections = sorted({c.section_title for c in chunks})
    return {
        "pdf": pdf_path,
        "chunks": len(chunks),
        "stored": stored,
        "sections": sections,
    }
