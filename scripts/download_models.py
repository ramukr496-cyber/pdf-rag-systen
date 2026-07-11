"""
ONE-TIME model downloader for fully-offline use.

Run this ONCE on a machine that has internet. It saves every model the offline
pipeline needs into local folders, so afterwards the app runs with no network:

    python scripts/download_models.py

Downloads:
  1. Embedding model  -> models/embed/           (sentence-transformers)
  2. Layout weights   -> models/doclaynet_yolo.pt (YOLO DocLayNet)

It also reminds you to pull the local LLM with Ollama:
    ollama pull llama3.2

This is the ONLY script that touches the network. Everything else runs offline.
"""
import os
import sys
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG


def download_embedder():
    from sentence_transformers import SentenceTransformer
    print(f"[1/2] downloading embedding model '{CFG.local_embed_model}' ...")
    model = SentenceTransformer(CFG.local_embed_model)
    os.makedirs(CFG.local_embed_path, exist_ok=True)
    model.save(CFG.local_embed_path)
    print(f"      saved to {CFG.local_embed_path}")


def download_layout_weights():
    if os.path.exists(CFG.layout_weights):
        print(f"[2/2] layout weights already present at {CFG.layout_weights}; skipping")
        return
    from huggingface_hub import hf_hub_download
    from src.layout_model.predict import _FALLBACK_HF_REPO, _FALLBACK_HF_FILE
    print(f"[2/2] downloading layout weights '{_FALLBACK_HF_REPO}' ...")
    src = hf_hub_download(repo_id=_FALLBACK_HF_REPO, filename=_FALLBACK_HF_FILE)
    os.makedirs(os.path.dirname(CFG.layout_weights) or ".", exist_ok=True)
    shutil.copy(src, CFG.layout_weights)
    print(f"      saved to {CFG.layout_weights}")


if __name__ == "__main__":
    download_embedder()
    download_layout_weights()
    print("\nAll model files are local now.")
    print("Next steps for fully-offline use:")
    print(f"  1. Install Ollama (https://ollama.com) and run:  ollama pull {CFG.ollama_model}")
    print("  2. In .env set:  OFFLINE_MODE=true")
    print("  3. Run ingest/query or the Streamlit app — no internet required.")
