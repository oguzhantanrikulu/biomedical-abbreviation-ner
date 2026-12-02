from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root
PREDICTIONS_DIR = OUTPUT_ROOT / "results" / "predictions"


def prediction_paths() -> list[str]:
    return [str(path) for path in sorted(PREDICTIONS_DIR.glob("*.csv"))]


def build_parser():
    parser = argparse.ArgumentParser(description="Run the full benchmark pipeline.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--classical-only", action="store_true", help="Run dataset and CRF steps without neural training.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and destination without executing them.")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    commands = [
        {
            "name": "dataset_analysis",
            "args": [sys.executable, str(ROOT / "scripts" / "run_dataset_analysis.py")],
            "supports_smoke_test": True,
        },
        {
            "name": "dataset_overlap_audit",
            "args": [sys.executable, str(ROOT / "scripts" / "audit_dataset_overlap.py")],
            "supports_smoke_test": False,
        },
        {
            "name": "crf_experiment",
            "args": [sys.executable, str(ROOT / "scripts" / "run_crf_experiment.py")],
            "supports_smoke_test": True,
        },
        {
            "name": "architecture_experiment",
            "args": [sys.executable, str(ROOT / "scripts" / "run_architecture_experiment.py")],
            "supports_smoke_test": True,
        },
        {
            "name": "crf_optimizer_experiment",
            "args": [sys.executable, str(ROOT / "scripts" / "run_crf_optimizer_experiment.py")],
            "supports_smoke_test": True,
        },
        {
            "name": "transformer_experiment",
            "args": [sys.executable, str(ROOT / "scripts" / "run_transformer_experiment.py")],
            "supports_smoke_test": True,
        },
        {
            "name": "transformer_optimizer_experiment",
            "args": [sys.executable, str(ROOT / "scripts" / "run_transformer_optimizer_experiment.py")],
            "supports_smoke_test": True,
        },
        {
            "name": "error_analysis",
            "args": [sys.executable, str(ROOT / "scripts" / "run_error_analysis.py")],
            "supports_smoke_test": False,
        },
        {
            "name": "build_results_tables",
            "args": [sys.executable, str(ROOT / "scripts" / "build_results_tables.py")],
            "supports_smoke_test": False,
        },
    ]
    if args.classical_only:
        commands = [c for c in commands if c["name"] not in {
            "architecture_experiment", "transformer_experiment", "transformer_optimizer_experiment"
        }]
    if args.smoke_test:
        for command in commands:
            if command["supports_smoke_test"]:
                command["args"].append("--smoke-test")
    if args.allow_cpu:
        for command in commands:
            if "transformer" in command["name"]:
                command["args"].append("--allow-cpu")
    if args.dry_run:
        print(json.dumps({"output_root": str(OUTPUT_ROOT), "commands": commands}, indent=2))
        return
    prepare_output_root(OUTPUT_ROOT)
    env = dict(os.environ, BIOMED_NER_OUTPUT_ROOT=str(OUTPUT_ROOT))
    (OUTPUT_ROOT / "run_manifest.json").write_text(
        json.dumps({"smoke_test": args.smoke_test, "commands": commands,
                    "output_root": str(OUTPUT_ROOT)}, indent=2), encoding="utf-8"
    )
    for command in commands:
        if command["name"] == "error_analysis":
            discovered_predictions = prediction_paths()
            if not discovered_predictions:
                raise FileNotFoundError(f"No prediction CSV files under {PREDICTIONS_DIR} before error analysis.")
            command["args"] += ["--predictions", *discovered_predictions]
        subprocess.run(command["args"], check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    main()
