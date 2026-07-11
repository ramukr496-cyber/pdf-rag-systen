"""Central configuration. All secrets come from environment variables / .env."""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # ---- Cohere ----
    cohere_api_key: str = os.getenv("CO_API_KEY", "")
    embed_model: str = os.getenv("COHERE_EMBED_MODEL", "embed-v4.0")
    chat_model: str = os.getenv("COHERE_CHAT_MODEL", "command-a-03-2025")
    embed_dim: int = int(os.getenv("COHERE_EMBED_DIM", "1536"))  # embed-v4.0 default

    # ---- Weaviate Cloud ----
    weaviate_url: str = os.getenv("WEAVIATE_URL", "")
    weaviate_api_key: str = os.getenv("WEAVIATE_API_KEY", "")
    collection_name: str = os.getenv("WEAVIATE_COLLECTION", "PdfChunks")

    # ---- Layout model ----
    # Path to trained weights. If it doesn't exist, predict.py falls back to a
    # pretrained DocLayNet checkpoint (downloaded from Hugging Face Hub).
    layout_weights: str = os.getenv("LAYOUT_WEIGHTS", "models/doclaynet_yolo.pt")
    layout_conf: float = float(os.getenv("LAYOUT_CONF", "0.25"))
    render_dpi: int = int(os.getenv("RENDER_DPI", "150"))

    # ---- Chunking ----
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "1800"))
    chunk_overlap_chars: int = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))

    # ---- Retrieval ----
    top_k: int = int(os.getenv("TOP_K", "6"))

    # ---- OFFLINE MODE ----
    # When true, use local models only (no internet, no API keys):
    #   embeddings -> sentence-transformers, vector DB -> Chroma (on disk),
    #   generation -> Ollama (local LLM). See README "Offline mode".
    offline_mode: bool = os.getenv("OFFLINE_MODE", "false").lower() in ("1", "true", "yes")
    local_embed_model: str = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    local_embed_path: str = os.getenv("LOCAL_EMBED_PATH", "models/embed")  # bundled copy for fully-offline use
    chroma_path: str = os.getenv("CHROMA_PATH", "chroma_db")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")

    # DocLayNet class names (order matters – must match training data.yaml)
    layout_classes: list = field(default_factory=lambda: [
        "Caption", "Footnote", "Formula", "List-item", "Page-footer",
        "Page-header", "Picture", "Section-header", "Table", "Text", "Title",
    ])

    def validate(self, need_weaviate=True, need_cohere=True):
        # Offline mode needs no API keys or cloud URLs at all.
        if self.offline_mode:
            return
        missing = []
        if need_cohere and not self.cohere_api_key:
            missing.append("CO_API_KEY")
        if need_weaviate and not self.weaviate_url:
            missing.append("WEAVIATE_URL")
        if need_weaviate and not self.weaviate_api_key:
            missing.append("WEAVIATE_API_KEY")
        if missing:
            raise EnvironmentError(
                f"Missing required environment variables: {', '.join(missing)}. "
                f"Copy .env.example to .env and fill them in."
            )


CFG = Config()
