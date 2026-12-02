from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.utils import configure_logging, save_dataframe


EXPECTED_COLUMNS = [
    "experiment_group",
    "system",
    "model_type",
    "feature_setup",
    "optimiser",
    "precision",
    "recall",
    "micro_f1",
    "ac_f1",
    "lf_f1",
    "weighted_f1",
    "token_accuracy",
    "notes",
    "source",
    "train_seconds",
]


def build_parser():
    parser = argparse.ArgumentParser(description="Aggregate results tables.")
    parser.add_argument(
        "--inputs",
        nargs="*",
        type=Path,
        default=[
            OUTPUT_ROOT / "results" / "crf_results.csv",
            OUTPUT_ROOT / "results" / "architecture_results.csv",
            OUTPUT_ROOT / "results" / "transformer_results.csv",
            OUTPUT_ROOT / "results" / "optimizer_results.csv",
            OUTPUT_ROOT / "results" / "crf_optimizer_results.csv",
        ],
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "results" / "results_summary.csv")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("build_results_tables", OUTPUT_ROOT / "results" / "logs" / "build_results_tables.log")
    frames = []
    for path in args.inputs:
        if path.exists():
            df = pd.read_csv(path)
            for col in EXPECTED_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            frames.append(df[EXPECTED_COLUMNS])
    if not frames:
        raise FileNotFoundError("No result CSV files were found to aggregate.")
    summary = pd.concat(frames, ignore_index=True)
    save_dataframe(summary, args.output)
    logger.info("Saved aggregated results to %s", args.output)


if __name__ == "__main__":
    main()

