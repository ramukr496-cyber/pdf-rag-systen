"""
Component factory: returns the online (Cohere + Weaviate) or offline
(sentence-transformers + Chroma + Ollama) implementation based on
CFG.offline_mode. Everything else in the app calls these, so switching modes is
a single .env change (OFFLINE_MODE=true).
"""
from __future__ import annotations

from config import CFG


def get_embedder():
    if CFG.offline_mode:
        from .embeddings.local_embed import LocalEmbedder
        return LocalEmbedder()
    from .embeddings import CohereEmbedder
    return CohereEmbedder()


def get_store():
    """Return a *connected* store (Weaviate or Chroma)."""
    if CFG.offline_mode:
        from .vectordb.chroma_store import ChromaStore
        return ChromaStore().connect()
    from .vectordb import WeaviateStore
    return WeaviateStore().connect()


def get_generator():
    if CFG.offline_mode:
        from .rag.generators import OllamaGenerator
        return OllamaGenerator()
    from .rag.generators import CohereGenerator
    return CohereGenerator()


def get_agent(store):
    from .rag import RagAgent
    return RagAgent(store, embedder=get_embedder(), generator=get_generator())


def mode_label() -> str:
    return "OFFLINE (local models)" if CFG.offline_mode else "ONLINE (Cohere + Weaviate)"
