"""Keep new runs separate from the versioned reference results.

Every process in run_all inherits the same output root. Individual scripts get
a fresh run directory unless --output-root or BIOMED_NER_OUTPUT_ROOT is set.
This module has no optional ML dependencies and performs no I/O on import.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def add_output_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-root", type=Path, default=None,
        help="Run directory containing results/ and docs/. Defaults to a fresh runs/ directory.",
    )


def resolve_output_root(argv=None, environ=None, project_root=None) -> Path:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    project = Path(project_root or PROJECT_ROOT).resolve()
    parser = argparse.ArgumentParser(add_help=False)
    add_output_argument(parser)
    options, _ = parser.parse_known_args(argv)
    selected = options.output_root or environ.get("BIOMED_NER_OUTPUT_ROOT")
    if selected:
        root = Path(selected).expanduser().resolve()
    else:
        mode = "smoke" if "--smoke-test" in argv else "full"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = project / "runs" / f"{mode}-{stamp}-{uuid.uuid4().hex[:8]}"
    # A typo must not turn the reference tree into a run destination.
    if root == project or any(root == project / folder for folder in ("results", "docs")):
        raise ValueError("Choose a run directory, not the repository root, results/ or docs/.")
    return root


def prepare_output_root(root: Path) -> None:
    for folder in ("results", "results/models", "docs"):
        (root / folder).mkdir(parents=True, exist_ok=True)


OUTPUT_ROOT = resolve_output_root()
