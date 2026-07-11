"""
Hard offline switch.

Call `enforce_offline()` at the start of any runtime entrypoint (app, ingest,
query) when OFFLINE_MODE is on. It sets the environment flags that make
Hugging Face libraries (used by sentence-transformers and ultralytics) refuse to
reach the network, so a fully-offline machine never hangs on a download attempt.

The one-time downloader (scripts/download_models.py) does NOT call this — it is
the only part allowed to use the network.
"""
import os


def enforce_offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    # ultralytics telemetry/analytics off
    os.environ["YOLO_OFFLINE"] = "1"


def is_offline_enforced() -> bool:
    return os.environ.get("HF_HUB_OFFLINE") == "1"
