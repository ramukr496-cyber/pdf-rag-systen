"""
Weaviate Cloud storage using the v4 Python client.

We bring our own vectors (from Cohere) rather than letting Weaviate vectorize,
so the collection is configured with self-provided vectors. This keeps the
embedding model fully under our control (embed-v4.0).

Use as a context manager so the gRPC connection is always closed:

    with WeaviateStore() as store:
        store.ensure_collection()
        store.add(chunks, vectors)
        hits = store.search(query_vector, top_k=6)
"""
from __future__ import annotations
from typing import Any

import weaviate
from weaviate.classes.init import Auth
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery

from config import CFG


class WeaviateStore:
    def __init__(self, url: str | None = None, api_key: str | None = None,
                 collection: str | None = None):
        self.url = url or CFG.weaviate_url
        self.api_key = api_key or CFG.weaviate_api_key
        self.collection_name = collection or CFG.collection_name
        self.client: weaviate.WeaviateClient | None = None

    # ---- connection lifecycle ----
    def connect(self):
        self.client = weaviate.connect_to_weaviate_cloud(
            cluster_url=self.url,
            auth_credentials=Auth.api_key(self.api_key),
        )
        return self

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()

    # ---- schema ----
    def ensure_collection(self, recreate: bool = False):
        assert self.client is not None
        exists = self.client.collections.exists(self.collection_name)
        if exists and recreate:
            self.client.collections.delete(self.collection_name)
            exists = False
        if not exists:
            self.client.collections.create(
                name=self.collection_name,
                # self-provided vectors: we insert Cohere embeddings directly
                vector_config=Configure.Vectors.self_provided(),
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="section_title", data_type=DataType.TEXT),
                    Property(name="doc_name", data_type=DataType.TEXT),
                    Property(name="page", data_type=DataType.INT),
                    Property(name="order", data_type=DataType.INT),
                    Property(name="region_types", data_type=DataType.TEXT_ARRAY),
                ],
            )
            print(f"[weaviate] created collection '{self.collection_name}'")
        else:
            print(f"[weaviate] using existing collection '{self.collection_name}'")

    # ---- write ----
    def add(self, properties_list: list[dict], vectors: list[list[float]]):
        assert self.client is not None
        coll = self.client.collections.get(self.collection_name)
        with coll.batch.dynamic() as batch:
            for props, vec in zip(properties_list, vectors):
                batch.add_object(properties=props, vector=vec)
        failed = coll.batch.failed_objects
        if failed:
            print(f"[weaviate] WARNING: {len(failed)} objects failed to import")
        return len(properties_list) - len(failed)

    # ---- read ----
    def search(self, query_vector: list[float], top_k: int | None = None,
               doc_name: str | None = None) -> list[dict[str, Any]]:
        assert self.client is not None
        from weaviate.classes.query import Filter

        coll = self.client.collections.get(self.collection_name)
        filters = None
        if doc_name:
            filters = Filter.by_property("doc_name").equal(doc_name)

        res = coll.query.near_vector(
            near_vector=query_vector,
            limit=top_k or CFG.top_k,
            filters=filters,
            return_metadata=MetadataQuery(distance=True),
        )
        hits = []
        for o in res.objects:
            hits.append({
                "text": o.properties.get("text", ""),
                "section_title": o.properties.get("section_title", ""),
                "doc_name": o.properties.get("doc_name", ""),
                "page": o.properties.get("page"),
                "distance": o.metadata.distance,
            })
        return hits
