"""
Retrieval-Augmented Generation agent.

Flow:
  question -> embed (query) -> vector search -> grounded prompt -> generate -> answer + sources

The agent is storage-, embedder-, and generator-agnostic: it works the same
whether it's given the online stack (Cohere + Weaviate) or the offline stack
(sentence-transformers + Chroma + Ollama). The prompt forces answers to stay
grounded in the retrieved passages and to cite section + page.
"""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer the user's question using ONLY "
    "the provided context passages, which were extracted from the user's PDF. "
    "If the answer is not in the context, say you could not find it in the document. "
    "Cite the section title and page number you used, in the form (Section, p.N)."
)


class RagAgent:
    def __init__(self, store, embedder=None, generator=None):
        # Lazy defaults keep online deps optional in offline mode.
        if embedder is None:
            from ..embeddings import CohereEmbedder
            embedder = CohereEmbedder()
        if generator is None:
            from .generators import CohereGenerator
            generator = CohereGenerator()
        self.store = store
        self.embedder = embedder
        self.generator = generator

    def retrieve(self, question: str, top_k=None, doc_name=None) -> list[dict]:
        qvec = self.embedder.embed_query(question)
        return self.store.search(qvec, top_k=top_k, doc_name=doc_name)

    @staticmethod
    def _format_context(hits: list[dict]) -> str:
        blocks = []
        for i, h in enumerate(hits, 1):
            head = f"[{i}] Section: {h['section_title']} | Page: {h['page']} | Doc: {h['doc_name']}"
            blocks.append(f"{head}\n{h['text']}")
        return "\n\n---\n\n".join(blocks)

    def answer(self, question: str, top_k=None, doc_name=None) -> dict:
        hits = self.retrieve(question, top_k=top_k, doc_name=doc_name)
        if not hits:
            return {"answer": "No relevant content was found in the document.",
                    "sources": []}

        context = self._format_context(hits)
        user_msg = (
            f"Context passages:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the context above and cite (Section, p.N)."
        )
        answer_text = self.generator.generate(SYSTEM_PROMPT, user_msg)
        return {"answer": answer_text, "sources": hits}
