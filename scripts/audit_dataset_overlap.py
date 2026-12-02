from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.data import audit_dataset_overlap, load_plod_dataset
from biomed_ner.utils import configure_logging, save_dataframe


def build_parser():
    parser = argparse.ArgumentParser(description="Audit duplicate and overlap artefacts in PLOD-CW-25.")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=OUTPUT_ROOT / "results" / "dataset_overlap_audit.csv",
    )
    parser.add_argument(
        "--output-examples",
        type=Path,
        default=OUTPUT_ROOT / "results" / "dataset_overlap_examples.csv",
    )
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("audit_dataset_overlap", OUTPUT_ROOT / "results" / "logs" / "audit_dataset_overlap.log")
    dataset = load_plod_dataset(cache_dir=args.cache_dir)
    summary_df, examples_df = audit_dataset_overlap(dataset)
    save_dataframe(summary_df, args.output_summary)
    save_dataframe(examples_df, args.output_examples)
    logger.info("Saved dataset overlap audit to %s", args.output_summary)
    logger.info("Saved dataset overlap examples to %s", args.output_examples)


if __name__ == "__main__":
    main()
