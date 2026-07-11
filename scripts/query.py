"""
Ask a question against the ingested PDFs (online or offline, per OFFLINE_MODE).

    python scripts/query.py "What is the refund policy?"
    python scripts/query.py "Summarize section 3" --doc mydoc.pdf
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CFG
from src import factory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--doc", default=None, help="restrict to one doc_name")
    ap.add_argument("--top_k", type=int, default=None)
    args = ap.parse_args()

    CFG.validate(need_weaviate=True, need_cohere=True)
    if CFG.offline_mode:
        from src.offline import enforce_offline
        enforce_offline()
    print(f"[mode] {factory.mode_label()}")

    store = factory.get_store()
    try:
        agent = factory.get_agent(store)
        result = agent.answer(args.question, top_k=args.top_k, doc_name=args.doc)
    finally:
        store.close()

    print("\n=== ANSWER ===\n")
    print(result["answer"])
    print("\n=== SOURCES ===")
    for i, s in enumerate(result["sources"], 1):
        print(f"[{i}] {s['section_title']} (p.{s['page']}, {s['doc_name']}) "
              f"dist={s['distance']:.3f}")


if __name__ == "__main__":
    main()
