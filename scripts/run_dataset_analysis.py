from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.data import LABELS, dataset_summary_rows, load_plod_dataset
from biomed_ner.utils import configure_logging, save_dataframe


def build_parser():
    parser = argparse.ArgumentParser(description="Run dataset analysis for PLOD-CW-25.")
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_ROOT / "results" / "dataset_summary.csv")
    parser.add_argument("--output-doc", type=Path, default=OUTPUT_ROOT / "docs" / "dataset.md")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--write-doc", action="store_true")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("dataset_analysis", OUTPUT_ROOT / "results" / "logs" / "dataset_analysis.log")
    dataset = load_plod_dataset(cache_dir=args.cache_dir)
    summary_df = dataset_summary_rows(dataset)
    save_dataframe(summary_df, args.output_csv)

    if args.write_doc:
        doc = f"""# Dataset

This repository uses the Hugging Face dataset `surrey-nlp/PLOD-CW-25`.

BIO labels:

- `B-AC`: abbreviation or acronym token
- `B-LF`: beginning of a long form
- `I-LF`: continuation token inside a long form
- `O`: outside any annotated abbreviation or long form span

The script-generated summary is stored in `{args.output_csv}`.
"""
        args.output_doc.parent.mkdir(parents=True, exist_ok=True)
        args.output_doc.write_text(doc, encoding="utf-8")
    logger.info("Saved dataset summary to %s", args.output_csv)


if __name__ == "__main__":
    main()
