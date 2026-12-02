from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.data import dataset_to_sentence_map, load_plod_dataset
from biomed_ner.metrics import build_prediction_dataframe, compute_entity_metrics, compute_token_metrics, merge_metric_dicts
from biomed_ner.models.crf import CRFConfig, predict_crf, train_crf
from biomed_ner.utils import configure_logging, save_dataframe, save_json, set_seed, timer


def build_parser():
    parser = argparse.ArgumentParser(description="Run CRF baseline experiments.")
    parser.add_argument("--feature-modes", nargs="+", default=["basic", "rich"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--save-models", action="store_true")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("crf_experiment", OUTPUT_ROOT / "results" / "logs" / "crf_experiment.log")
    set_seed(args.seed)
    dataset = load_plod_dataset(cache_dir=args.cache_dir)
    sentence_map = dataset_to_sentence_map(dataset, smoke_test=args.smoke_test)

    results = []
    for feature_mode in args.feature_modes:
        config = CRFConfig(feature_mode=feature_mode)
        with timer() as train_timer:
            model = train_crf(sentence_map["train"], config)
        predictions = predict_crf(model, sentence_map["test"], feature_mode)
        metrics = merge_metric_dicts(
            compute_entity_metrics([s.labels for s in sentence_map["test"]], predictions),
            compute_token_metrics([s.labels for s in sentence_map["test"]], predictions),
        )
        metrics.update(
            {
                "experiment_group": "crf_baselines",
                "system": f"CRF-{feature_mode}",
                "model_type": "crf",
                "feature_setup": feature_mode,
                "optimiser": config.algorithm,
                "notes": "smoke_test" if args.smoke_test else "full_run",
                "source": "rerun",
                "train_seconds": round(train_timer["seconds"], 3),
            }
        )
        results.append(metrics)
        pred_df = build_prediction_dataframe(sentence_map["test"], predictions, system_name=f"CRF-{feature_mode}")
        save_dataframe(pred_df, OUTPUT_ROOT / "results" / "predictions" / f"crf_{feature_mode}_predictions.csv")
        if args.save_models:
            joblib.dump(model, OUTPUT_ROOT / "results" / "models" / f"crf_{feature_mode}.joblib")
        logger.info("Completed CRF %s: weighted_f1=%.4f", feature_mode, metrics["weighted_f1"])

    save_dataframe(pd.DataFrame(results), OUTPUT_ROOT / "results" / "crf_results.csv")
    save_json(results, OUTPUT_ROOT / "results" / "logs" / "crf_results.json")


if __name__ == "__main__":
    main()

