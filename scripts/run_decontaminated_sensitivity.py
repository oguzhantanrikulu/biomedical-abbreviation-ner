from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.run_paths import OUTPUT_ROOT, add_output_argument, prepare_output_root

from biomed_ner.data import dataset_to_sentence_map, decontaminate_train_sentences, load_plod_dataset
from biomed_ner.metrics import (
    build_prediction_dataframe,
    compute_entity_metrics,
    compute_token_metrics,
    merge_metric_dicts,
)
from biomed_ner.models.crf import CRFConfig, predict_crf, train_crf
from biomed_ner.models.transformer_ner import TransformerConfig, predict_transformer, train_transformer
from biomed_ner.utils import configure_logging, save_dataframe, save_json, set_seed, timer


def build_parser():
    parser = argparse.ArgumentParser(description="Run decontaminated-train sensitivity checks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging(
        "decontaminated_sensitivity",
        OUTPUT_ROOT / "results" / "logs" / "decontaminated_sensitivity.log",
    )
    set_seed(args.seed)
    dataset = load_plod_dataset(cache_dir=args.cache_dir)
    sentence_map = dataset_to_sentence_map(dataset, smoke_test=args.smoke_test)
    cleaned_map, metadata = decontaminate_train_sentences(sentence_map)
    gold_test = [sentence.labels for sentence in cleaned_map["test"]]
    results = []

    with timer() as train_timer:
        crf_model = train_crf(cleaned_map["train"], CRFConfig(feature_mode="rich"))
    crf_predictions = predict_crf(crf_model, cleaned_map["test"], "rich")
    crf_metrics = merge_metric_dicts(
        compute_entity_metrics(gold_test, crf_predictions),
        compute_token_metrics(gold_test, crf_predictions),
    )
    crf_metrics.update(
        {
            "experiment_group": "decontaminated_sensitivity",
            "system": "CRF-rich",
            "model_type": "crf",
            "feature_setup": "rich",
            "optimiser": "lbfgs",
            "notes": "decontaminated_train",
            "source": "rerun",
            "train_seconds": round(train_timer["seconds"], 3),
            **metadata,
        }
    )
    results.append(crf_metrics)
    save_dataframe(
        build_prediction_dataframe(cleaned_map["test"], crf_predictions, system_name="CRF-rich-decontaminated"),
        OUTPUT_ROOT / "results" / "predictions" / "crf_rich_decontaminated_predictions.csv",
    )
    logger.info("CRF-rich decontaminated weighted_f1=%.4f", crf_metrics["weighted_f1"])

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is not available. Re-run with --allow-cpu to run slowly on CPU.")

    transformer_config = TransformerConfig(
        model_name="roberta-base",
        num_train_epochs=1 if args.smoke_test else 3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=1 if args.smoke_test else 2,
        max_length=args.max_length,
        fp16=torch.cuda.is_available(),
        require_cuda=not args.allow_cpu,
    )
    checkpoint_dir = OUTPUT_ROOT / "results" / "checkpoints" / "decontaminated_roberta"
    with timer() as train_timer:
        trainer, tokenizer = train_transformer(
            cleaned_map["train"],
            cleaned_map["validation"],
            transformer_config,
            checkpoint_dir,
        )
    roberta_predictions = predict_transformer(
        trainer,
        tokenizer,
        cleaned_map["test"],
        transformer_config.model_name,
        transformer_config.max_length,
    )
    roberta_metrics = merge_metric_dicts(
        compute_entity_metrics(gold_test, roberta_predictions),
        compute_token_metrics(gold_test, roberta_predictions),
    )
    roberta_metrics.update(
        {
            "experiment_group": "decontaminated_sensitivity",
            "system": "roberta",
            "model_type": "roberta-base",
            "feature_setup": "token_classification",
            "optimiser": "adamw",
            "notes": "decontaminated_train",
            "source": "rerun",
            "train_seconds": round(train_timer["seconds"], 3),
            **metadata,
        }
    )
    results.append(roberta_metrics)
    save_dataframe(
        build_prediction_dataframe(cleaned_map["test"], roberta_predictions, system_name="roberta-decontaminated"),
        OUTPUT_ROOT / "results" / "predictions" / "transformer_roberta_decontaminated.csv",
    )
    logger.info("RoBERTa decontaminated weighted_f1=%.4f", roberta_metrics["weighted_f1"])

    results_df = pd.DataFrame(results)
    save_dataframe(results_df, OUTPUT_ROOT / "results" / "decontaminated_results.csv")
    save_json(metadata, OUTPUT_ROOT / "results" / "logs" / "decontaminated_train_metadata.json")

    if checkpoint_dir.exists() and not args.keep_checkpoints:
        shutil.rmtree(checkpoint_dir)


if __name__ == "__main__":
    main()
