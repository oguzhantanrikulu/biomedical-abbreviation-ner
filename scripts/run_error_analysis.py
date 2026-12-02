from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.metrics import confusion_pairs, summarize_error_taxonomy
from biomed_ner.utils import configure_logging, save_dataframe


def discover_prediction_files() -> list[Path]:
    return sorted((OUTPUT_ROOT / "results" / "predictions").glob("*.csv"))


def build_parser():
    parser = argparse.ArgumentParser(description="Run corrected error analysis.")
    parser.add_argument(
        "--predictions",
        nargs="*",
        type=Path,
        default=[],
        help="Prediction CSV files. If omitted, the script auto-discovers CSV files under results/predictions/.",
    )
    parser.add_argument("--write-doc", action="store_true")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("error_analysis", OUTPUT_ROOT / "results" / "logs" / "error_analysis.log")

    if args.predictions:
        prediction_paths = args.predictions
    else:
        prediction_paths = discover_prediction_files()

    if not prediction_paths:
        raise FileNotFoundError(
            "No prediction CSV files were found. Run the experiment scripts first or pass --predictions explicitly."
        )

    frames = [pd.read_csv(path) for path in prediction_paths]
    source = "rerun"

    predictions = pd.concat(frames, ignore_index=True)
    summary = summarize_error_taxonomy(predictions)
    summary["source"] = source
    save_dataframe(summary, OUTPUT_ROOT / "results" / "error_analysis_summary.csv")
    save_dataframe(confusion_pairs(predictions), OUTPUT_ROOT / "results" / "error_confusion_pairs.csv")

    if args.write_doc:
        doc = f"""# Error Analysis

Source: `{source}`.

This analysis uses the corrected biomedical abbreviation taxonomy:

- missed long-form starts: `B-LF -> O`
- missed long-form continuations: `I-LF -> O`
- false long-form continuations: `O -> I-LF`
- missed abbreviations: `B-AC -> O`
- false abbreviation predictions: `O -> B-AC`
- boundary errors: `B-LF <-> I-LF`
- wrong entity-type confusions: `B-AC <-> B-LF/I-LF`
"""
        (OUTPUT_ROOT / "docs" / "error_analysis.md").write_text(doc, encoding="utf-8")
    logger.info("Saved error analysis summary from %s source using %d prediction files", source, len(prediction_paths))


if __name__ == "__main__":
    main()
