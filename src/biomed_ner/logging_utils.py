from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .utils import save_jsonl_row


def log_prediction_event(path: Path, payload: Dict[str, Any]) -> None:
    save_jsonl_row(payload, path)

