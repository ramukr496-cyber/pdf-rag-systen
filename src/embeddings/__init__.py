"""Lazy exports so offline mode doesn't require cohere, and vice versa."""

def __getattr__(name):
    if name == "CohereEmbedder":
        from .cohere_embed import CohereEmbedder
        return CohereEmbedder
    if name == "LocalEmbedder":
        from .local_embed import LocalEmbedder
        return LocalEmbedder
    raise AttributeError(f"module {__name__} has no attribute {name}")
