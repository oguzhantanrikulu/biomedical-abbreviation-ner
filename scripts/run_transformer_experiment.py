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
from biomed_ner.models.transformer_ner import TransformerConfig, predict_transformer, train_transformer
from biomed_ner.utils import configure_logging, save_dataframe, set_seed, timer


MODEL_ALIASES = {
    "bert": "bert-base-cased",
    "roberta": "roberta-base",
    "biobert": "dmis-lab/biobert-base-cased-v1.1",
}


def build_parser():
    parser = argparse.ArgumentParser(description="Run transformer token-classification baselines.")
    parser.add_argument("--models", nargs="+", default=["bert", "roberta"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--write-doc", action="store_true")
    add_output_argument(parser)
    return parser


def main():
    args = build_parser().parse_args()
    prepare_output_root(OUTPUT_ROOT)
    logger = configure_logging("transformer_experiment", OUTPUT_ROOT / "results" / "logs" / "transformer_experiment.log")
    set_seed(args.seed)
    dataset = load_plod_dataset(cache_dir=args.cache_dir)
    sentence_map = dataset_to_sentence_map(dataset, smoke_test=args.smoke_test)
    gold_test = [sentence.labels for sentence in sentence_map["test"]]

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is not available. Re-run with --allow-cpu to run slowly on CPU.")

    results = []
    for model_key in args.models:
        model_name = MODEL_ALIASES.get(model_key, model_key)
        try:
            config = TransformerConfig(
                model_name=model_name,
                num_train_epochs=1 if args.smoke_test else 3,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=4,
                gradient_accumulation_steps=1 if args.smoke_test else 2,
                max_length=args.max_length,
                fp16=torch.cuda.is_available(),
                require_cuda=not args.allow_cpu,
            )
            output_dir = OUTPUT_ROOT / "results" / "checkpoints" / model_key
            with timer() as train_timer:
                trainer, tokenizer = train_transformer(
                    sentence_map["train"], sentence_map["validation"], config, output_dir
                )
            predictions = predict_transformer(trainer, tokenizer, sentence_map["test"], model_name, config.max_length)
            metrics = merge_metric_dicts(
                compute_entity_metrics(gold_test, predictions),
                compute_token_metrics(gold_test, predictions),
            )
            metrics.update(
                {
                    "experiment_group": "transformer_baselines",
                    "system": model_key,
                    "model_type": model_name,
                    "feature_setup": "token_classification",
                    "optimiser": config.optimizer_name,
                    "notes": "smoke_test" if args.smoke_test else "full_run",
                    "source": "rerun",
                    "train_seconds": round(train_timer["seconds"], 3),
                }
            )
            results.append(metrics)
            pred_df = build_prediction_dataframe(sentence_map["test"], predictions, system_name=model_key)
            save_dataframe(pred_df, OUTPUT_ROOT / "results" / "predictions" / f"transformer_{model_key}.csv")
            save_dataframe(pd.DataFrame(results), OUTPUT_ROOT / "results" / "transformer_results.csv")
            logger.info("%s weighted_f1=%.4f", model_key, metrics["weighted_f1"])
        except Exception as exc:
            logger.exception("Transformer run failed for %s", model_key)
            if not args.continue_on_error:
                raise

    if results:
        save_dataframe(pd.DataFrame(results), OUTPUT_ROOT / "results" / "transformer_results.csv")

    if args.write_doc:
        doc = """# Transformer Results

Every run starts from the original pretrained checkpoint. Optimizer comparisons must also reinitialize the model before each run.
"""
        (OUTPUT_ROOT / "docs" / "transformer_results.md").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    main()
