from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.data import dataset_to_sentence_map, load_plod_dataset
from biomed_ner.metrics import compute_entity_metrics, compute_token_metrics, merge_metric_dicts
from biomed_ner.models.crf import CRFConfig, predict_crf, train_crf
from biomed_ner.utils import configure_logging, save_dataframe, set_seed, timer


def build_parser():
    parser = argparse.ArgumentParser(description="Compare CRF optimizers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("crf_optimizer_experiment", OUTPUT_ROOT / "results" / "logs" / "crf_optimizer_experiment.log")
    set_seed(args.seed)
    dataset = load_plod_dataset(cache_dir=args.cache_dir)
    sentence_map = dataset_to_sentence_map(dataset, smoke_test=args.smoke_test)
    gold_test = [sentence.labels for sentence in sentence_map["test"]]

    configs = [
        ("lbfgs_default", CRFConfig(feature_mode="rich", algorithm="lbfgs", c1=0.1, c2=0.1)),
        ("l2sgd_default", CRFConfig(feature_mode="rich", algorithm="l2sgd", c1=0.0, c2=0.1)),
        ("ap", CRFConfig(feature_mode="rich", algorithm="ap", c1=0.0, c2=0.0)),
        ("pa", CRFConfig(feature_mode="rich", algorithm="pa", c1=0.0, c2=0.0)),
        ("lbfgs_c1_0_5_c2_0_05", CRFConfig(feature_mode="rich", algorithm="lbfgs", c1=0.5, c2=0.05)),
    ]

    results = []
    for run_name, config in configs:
        with timer() as train_timer:
            model = train_crf(sentence_map["train"], config)
        predictions = predict_crf(model, sentence_map["test"], config.feature_mode)
        metrics = merge_metric_dicts(
            compute_entity_metrics(gold_test, predictions),
            compute_token_metrics(gold_test, predictions),
        )
        metrics.update(
            {
                "experiment_group": "crf_optimizer",
                "system": run_name,
                "model_type": "crf",
                "feature_setup": config.feature_mode,
                "optimiser": config.algorithm,
                "notes": f"c1={config.c1}, c2={config.c2}",
                "source": "rerun",
                "train_seconds": round(train_timer["seconds"], 3),
            }
        )
        results.append(metrics)
        logger.info("%s weighted_f1=%.4f", run_name, metrics["weighted_f1"])

    save_dataframe(pd.DataFrame(results), OUTPUT_ROOT / "results" / "crf_optimizer_results.csv")


if __name__ == "__main__":
    main()

