from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = ROOT / "results" / "predictions"


def prediction_paths() -> list[str]:
    return [str(path) for path in sorted(PREDICTIONS_DIR.glob("*.csv"))]


def build_parser():
    parser = argparse.ArgumentParser(description="Run the full benchmark pipeline.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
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
    if args.smoke_test:
        for command in commands:
            if command["supports_smoke_test"]:
                command["args"].append("--smoke-test")
    if args.allow_cpu:
        for command in commands:
            if "transformer" in command["name"]:
                command["args"].append("--allow-cpu")
    for command in commands:
        subprocess.run(command["args"], check=True, cwd=ROOT)
        if command["name"] == "transformer_optimizer_experiment":
            discovered_predictions = prediction_paths()
            if not discovered_predictions:
                raise FileNotFoundError(
                    "run_all.py expected prediction CSV files under results/predictions/ before error analysis."
                )
            for downstream_command in commands:
                if downstream_command["name"] == "error_analysis":
                    downstream_command["args"] = downstream_command["args"] + ["--predictions", *discovered_predictions]
                    break


if __name__ == "__main__":
    main()
