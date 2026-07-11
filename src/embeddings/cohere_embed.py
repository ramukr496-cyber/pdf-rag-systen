"""
Cohere embeddings (embed-v4.0) via the ClientV2 SDK.

Cohere requires an `input_type` that differs between indexing and querying:
  - documents you store  -> "search_document"
  - user questions       -> "search_query"
Using the right type on each side measurably improves retrieval quality.
"""
from __future__ import annotations
import cohere

from config import CFG


class CohereEmbedder:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.client = cohere.ClientV2(api_key=api_key or CFG.cohere_api_key)
        self.model = model or CFG.embed_model

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        # embed-v4.0 handles large batches, but keep requests modest and robust
        BATCH = 96
        for i in range(0, len(texts), BATCH):
            batch = texts[i:i + BATCH]
            resp = self.client.embed(
                model=self.model,
                texts=batch,
                input_type=input_type,
                embedding_types=["float"],
            )
            vectors.extend(resp.embeddings.float_)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "search_document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "search_query")[0]
