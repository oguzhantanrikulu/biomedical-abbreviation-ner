from __future__ import annotations

import json
import logging
import random
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterator, Optional

import numpy as np
import pandas as pd
import yaml

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def configure_logging(name: str, log_path: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_path is not None:
        ensure_dir(log_path.parent)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_json(data: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(make_json_safe(data), handle, indent=2)


def save_jsonl_row(row: Dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(make_json_safe(row)) + "\n")


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


def make_json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return make_json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


@contextmanager
def timer() -> Iterator[Dict[str, float]]:
    state: Dict[str, float] = {}
    start = perf_counter()
    try:
        yield state
    finally:
        state["seconds"] = perf_counter() - start


def relative_to_root(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def cuda_summary() -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "torch_available": torch is not None,
        "torch_version": getattr(torch, "__version__", None),
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "devices": [],
    }
    if torch is None:
        return summary
    summary["cuda_available"] = torch.cuda.is_available()
    summary["cuda_version"] = torch.version.cuda
    summary["device_count"] = torch.cuda.device_count()
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        summary["devices"].append(
            {
                "index": idx,
                "name": torch.cuda.get_device_name(idx),
                "total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
                "capability": f"{props.major}.{props.minor}",
            }
        )
    return summary

