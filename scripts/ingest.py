"""
Ingest one or more PDFs into the vector store (Weaviate online, or Chroma offline).

    python scripts/ingest.py path/to/file.pdf [more.pdf ...] [--recreate]
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG
from src.pipeline import ingest_pdf
from src.layout_model import LayoutModel
from src import factory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="+", help="PDF file paths")
    ap.add_argument("--recreate", action="store_true",
                    help="drop and recreate the collection before loading")
    args = ap.parse_args()

    CFG.validate(need_weaviate=True, need_cohere=True)
    if CFG.offline_mode:
        from src.offline import enforce_offline
        enforce_offline()
    print(f"[mode] {factory.mode_label()}")

    model = LayoutModel()               # load once, reuse across PDFs
    embedder = factory.get_embedder()
    store = factory.get_store()
    try:
        first = True
        for pdf in args.pdfs:
            summary = ingest_pdf(
                pdf, store, model=model, embedder=embedder,
                recreate=args.recreate and first,
            )
            first = False
            print(f"[ingest] {summary['pdf']}: {summary['chunks']} chunks, "
                  f"{summary['stored']} stored")
            for s in summary.get("sections", [])[:20]:
                print(f"         · {s}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
