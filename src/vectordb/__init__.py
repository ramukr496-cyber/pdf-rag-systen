"""Lazy exports so importing one backend never requires the other's package."""

def __getattr__(name):
    if name == "WeaviateStore":
        from .weaviate_store import WeaviateStore
        return WeaviateStore
    if name == "ChromaStore":
        from .chroma_store import ChromaStore
        return ChromaStore
    raise AttributeError(f"module {__name__} has no attribute {name}")
