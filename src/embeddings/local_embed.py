"""
Offline embeddings using sentence-transformers.

Prefers a locally-bundled copy at CFG.local_embed_path (created by
scripts/download_models.py) so it works with zero network access. Falls back to
the model name (which triggers a one-time download) only if no local copy exists.
Same interface as CohereEmbedder.
"""
from __future__ import annotations
import os

from config import CFG


class LocalEmbedder:
    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        # bundled local folder wins; otherwise use the hub name
        if os.path.isdir(CFG.local_embed_path):
            source = CFG.local_embed_path
        else:
            source = model_name or CFG.local_embed_model
        self.source = source
        self.model = SentenceTransformer(source)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode(
            [text], normalize_embeddings=True, show_progress_bar=False,
        )[0]
        return vec.tolist()
