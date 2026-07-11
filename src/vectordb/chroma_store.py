"""
Offline vector store using Chroma.

Chroma runs in-process and persists to a local folder — no server, no Docker,
no internet. Same interface as WeaviateStore (ensure_collection / add / search /
context manager) so the pipeline and agent use it interchangeably.
"""
from __future__ import annotations
from typing import Any
import uuid

from config import CFG


class ChromaStore:
    def __init__(self, path: str | None = None, collection: str | None = None):
        self.path = path or CFG.chroma_path
        self.collection_name = collection or CFG.collection_name
        self.client = None
        self._coll = None

    # ---- lifecycle (mirror WeaviateStore) ----
    def connect(self):
        import chromadb

        self.client = chromadb.PersistentClient(path=self.path)
        return self

    def close(self):
        self.client = None
        self._coll = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()

    # ---- schema ----
    def ensure_collection(self, recreate: bool = False):
        assert self.client is not None
        if recreate:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass
        # cosine distance matches normalized embeddings
        self._coll = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[chroma] using collection '{self.collection_name}' at {self.path}")

    def _collection(self):
        if self._coll is None:
            self.ensure_collection()
        return self._coll

    # ---- write ----
    def add(self, properties_list: list[dict], vectors: list[list[float]]):
        coll = self._collection()
        ids, docs, metas = [], [], []
        for props in properties_list:
            ids.append(str(uuid.uuid4()))
            docs.append(props.get("text", ""))
            # Chroma metadata must be scalar -> flatten region_types list to str
            meta = {
                "section_title": props.get("section_title", ""),
                "doc_name": props.get("doc_name", ""),
                "page": int(props.get("page") or 0),
                "order": int(props.get("order") or 0),
                "region_types": ", ".join(props.get("region_types", []) or []),
            }
            metas.append(meta)
        coll.add(ids=ids, embeddings=vectors, documents=docs, metadatas=metas)
        return len(ids)

    # ---- read ----
    def search(self, query_vector: list[float], top_k: int | None = None,
               doc_name: str | None = None) -> list[dict[str, Any]]:
        coll = self._collection()
        if coll.count() == 0:
            return []
        where = {"doc_name": doc_name} if doc_name else None
        res = coll.query(
            query_embeddings=[query_vector],
            n_results=top_k or CFG.top_k,
            where=where,
        )
        hits = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for text, meta, dist in zip(docs, metas, dists):
            hits.append({
                "text": text,
                "section_title": meta.get("section_title", ""),
                "doc_name": meta.get("doc_name", ""),
                "page": meta.get("page"),
                "distance": dist,
            })
        return hits
