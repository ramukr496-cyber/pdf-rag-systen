# PDF Layout-Aware RAG Agent

Train an ML model to recognize a PDF's **sections and layout**, use it to chunk
documents by structure (not blind character windows), embed those chunks with
**Cohere**, store them in **Weaviate Cloud**, and answer questions about any
uploaded PDF through an AI agent.

```
PDF ─► [Layout model: YOLO11 on DocLayNet] ─► regions (Title/Section-header/Text/Table/List…)
    ─► [Layout-aware chunker] ─► section chunks + metadata
    ─► [Cohere embed-v4.0] ─► vectors
    ─► [Weaviate Cloud] ─► stored
Question ─► [Cohere embed] ─► [Weaviate near-vector search] ─► [Cohere command-a] ─► grounded answer + sources
```

## Why an ML layout model instead of naive splitting
A layout detector labels every region on the page — `Title`, `Section-header`,
`Text`, `List-item`, `Table`, `Caption`, `Formula`, `Picture`, `Page-header/footer`.
The chunker then groups regions into real sections (a heading opens a section;
following text belongs to it), keeps tables intact, orders multi-column pages
correctly, and attaches the section title + page to every chunk. Retrieval and
answers are far more precise because chunks respect document structure.

## The model
- Backbone: **Ultralytics YOLO11** object detection.
- Data: **DocLayNet** (80k human-annotated pages, 11 classes).
- Trainable end-to-end; a community DocLayNet checkpoint is auto-downloaded as a
  fallback so you can run the pipeline before training your own.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in your keys
```

`.env` needs a Cohere key (`CO_API_KEY`) and a Weaviate Cloud URL + admin API key
(`WEAVIATE_URL`, `WEAVIATE_API_KEY`). Create a free cluster at weaviate.io and a
key at dashboard.cohere.com.

## Train the layout model (optional but recommended)
1. Get DocLayNet in YOLO format (an already-converted copy, or convert the COCO
   release with `python -m src.layout_model.dataset --coco train.json --images images/train --out labels/train`, then `write_data_yaml`).
2. Train / fine-tune:
```bash
python -m src.layout_model.train --data /path/to/doclaynet/data.yaml \
    --model yolo11m.pt --epochs 50 --imgsz 1024 --batch 8 --device 0
```
The best checkpoint is copied to `models/doclaynet_yolo.pt` (set by `LAYOUT_WEIGHTS`).

## Ingest PDFs
```bash
python scripts/ingest.py mydoc.pdf --recreate
python scripts/ingest.py a.pdf b.pdf c.pdf
```

## Ask questions
```bash
python scripts/query.py "What is the refund policy?"
python scripts/query.py "Summarize the methodology section" --doc paper.pdf
```

## Run the AI agent UI
```bash
streamlit run app/streamlit_app.py
```
Upload a PDF, click **Ingest**, then ask questions. Answers cite the section and
page they came from, with the source passages shown underneath.

## Project layout
```
config.py                     env-driven settings
src/layout_model/             YOLO training, DocLayNet prep, inference wrapper
src/chunking/                 layout-aware chunker (sections, tables, columns)
src/embeddings/               Cohere embed-v4.0 wrapper
src/vectordb/                 Weaviate Cloud v4 store (self-provided vectors)
src/rag/                      retrieve + generate agent (command-a)
src/pipeline.py               PDF -> chunks -> embeddings -> Weaviate
scripts/                      ingest.py, query.py CLIs
app/streamlit_app.py          upload + Q&A UI
```

## Offline mode (100% local, no internet or API keys)
The same app can run fully on your machine. Flip one switch and the pipeline
swaps Cohere for local embeddings, Weaviate for an on-disk Chroma store, and
`command-a` for a local Ollama LLM. The layout model already runs locally.

| Piece        | Online (default)      | Offline                          |
|--------------|-----------------------|----------------------------------|
| Embeddings   | Cohere `embed-v4.0`   | sentence-transformers (local)    |
| Vector DB    | Weaviate Cloud        | Chroma (local folder, no Docker) |
| Generation   | Cohere `command-a`    | Ollama local LLM (e.g. llama3.2) |
| Layout model | local YOLO            | local YOLO (unchanged)           |

**One-time setup (on a machine WITH internet):**
```bash
pip install -r requirements.txt
python scripts/download_models.py        # saves embedder + layout model locally
# install Ollama from https://ollama.com, then:
ollama pull llama3.2
```
`download_models.py` is the only part that uses the network. It writes the
embedding model to `models/embed/` and the layout weights to
`models/doclaynet_yolo.pt`.

**Switch to offline** in `.env`:
```
OFFLINE_MODE=true
```
With `OFFLINE_MODE=true`, the app sets hard offline flags (`HF_HUB_OFFLINE`,
`TRANSFORMERS_OFFLINE`) so nothing can reach the network — it loads the bundled
local models, uses Chroma on disk, and generates with your local Ollama model.
Ingest and ask exactly as before:
```bash
python scripts/ingest.py mydoc.pdf --recreate
python scripts/query.py "What is the refund policy?"
# or: streamlit run app/streamlit_app.py
```
After the one-time download, you can pull the network cable — ingest and Q&A run
with **zero internet** and no data leaves your machine. (If a model is missing,
the app tells you to run `download_models.py` instead of silently hanging.)

Trade-offs: a small local LLM won't match `command-a`'s answer quality, and local
models lean on your CPU/GPU. For a laptop without a strong GPU the online stack is
snappier; offline wins on privacy and zero API cost.

## Notes
- Weaviate v4 uses gRPC; keep ports open and always close the client (the code
  uses context managers / `store.close()`).
- Cohere `embed-v4.0` uses `input_type="search_document"` when indexing and
  `"search_query"` when querying — both handled for you.
- `co.generate()` is deprecated; this project uses the Chat API (`command-a-03-2025`).
- Model IDs and dimensions are configurable in `.env`.
