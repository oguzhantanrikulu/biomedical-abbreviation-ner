from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.data import dataset_to_sentence_map, load_plod_dataset
from biomed_ner.metrics import build_prediction_dataframe, compute_entity_metrics, compute_token_metrics, merge_metric_dicts
from biomed_ner.models.bilstm import BiLSTMConfig, predict_bilstm, train_bilstm
from biomed_ner.models.classical import LinearSVCConfig, predict_linear_svc, train_linear_svc
from biomed_ner.models.crf import CRFConfig, predict_crf, train_crf
from biomed_ner.utils import configure_logging, save_dataframe, save_json, set_seed, timer


def slugify(text: str) -> str:
    normalized = text.lower().replace("+", "plus").replace("-", "_").replace(" ", "_")
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def build_parser():
    parser = argparse.ArgumentParser(description="Run architecture comparison benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--write-doc", action="store_true")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("architecture_experiment", OUTPUT_ROOT / "results" / "logs" / "architecture_experiment.log")
    set_seed(args.seed)
    dataset = load_plod_dataset(cache_dir=args.cache_dir)
    sentence_map = dataset_to_sentence_map(dataset, smoke_test=args.smoke_test)
    gold_test = [sentence.labels for sentence in sentence_map["test"]]
    results = []

    systems = []

    with timer() as train_timer:
        crf_model = train_crf(sentence_map["train"], CRFConfig(feature_mode="rich"))
    systems.append(
        {
            "system_id": "System A",
            "system_name": "CRF + rich features",
            "model_type": "crf",
            "feature_setup": "rich_features",
            "optimiser": "default",
            "predictions": predict_crf(crf_model, sentence_map["test"], "rich"),
            "train_seconds": round(train_timer["seconds"], 3),
        }
    )

    with timer() as train_timer:
        svc_model, vectorizer = train_linear_svc(sentence_map["train"], LinearSVCConfig(feature_mode="rich"))
    systems.append(
        {
            "system_id": "System B",
            "system_name": "Linear-SVC",
            "model_type": "linear_svc",
            "feature_setup": "rich_features",
            "optimiser": "default",
            "predictions": predict_linear_svc(svc_model, vectorizer, sentence_map["test"], "rich"),
            "train_seconds": round(train_timer["seconds"], 3),
        }
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bilstm_config = BiLSTMConfig(
        epochs=3 if args.smoke_test else 10,
        batch_size=16 if args.smoke_test else 32,
        device=device,
    )
    with timer() as train_timer:
        bilstm_model, token_to_id, _, id_to_label, history = train_bilstm(
            sentence_map["train"], sentence_map["validation"], bilstm_config
        )
    bilstm_predictions = predict_bilstm(
        bilstm_model,
        sentence_map["test"],
        token_to_id,
        id_to_label,
        batch_size=bilstm_config.batch_size,
        device_name=device,
    )
    save_json(history, OUTPUT_ROOT / "results" / "logs" / "bilstm_history.json")
    systems.append(
        {
            "system_id": "System C",
            "system_name": "BiLSTM",
            "model_type": "bilstm",
            "feature_setup": "learned_embeddings",
            "optimiser": "adam",
            "predictions": bilstm_predictions,
            "train_seconds": round(train_timer["seconds"], 3),
        }
    )

    prediction_frames = []
    for system in systems:
        system_id = system["system_id"]
        system_name = system["system_name"]
        predictions = system["predictions"]
        metrics = merge_metric_dicts(
            compute_entity_metrics(gold_test, predictions),
            compute_token_metrics(gold_test, predictions),
        )
        metrics.update(
            {
                "experiment_group": "architecture",
                "system": system_id,
                "model_type": system["model_type"],
                "feature_setup": system["feature_setup"],
                "optimiser": system["optimiser"],
                "notes": system_name,
                "source": "rerun",
                "train_seconds": system["train_seconds"],
            }
        )
        results.append(metrics)
        pred_df = build_prediction_dataframe(sentence_map["test"], predictions, system_name=f"{system_id}-{system_name}")
        prediction_frames.append(pred_df)
        save_dataframe(
            pred_df,
            OUTPUT_ROOT / "results" / "predictions" / f"{slugify(system_id)}_{slugify(system_name)}.csv",
        )
        logger.info("%s %s weighted_f1=%.4f", system_id, system_name, metrics["weighted_f1"])

    save_dataframe(pd.DataFrame(results), OUTPUT_ROOT / "results" / "architecture_results.csv")
    save_dataframe(pd.concat(prediction_frames, ignore_index=True), OUTPUT_ROOT / "results" / "architecture_predictions.csv")

    if args.write_doc:
        doc = """# Architecture Comparison

Systems are named consistently throughout the cleaned repository:

- System A: CRF + rich features
- System B: Linear-SVC
- System C: BiLSTM
"""
        (OUTPUT_ROOT / "docs" / "architecture_comparison.md").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    main()
