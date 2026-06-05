from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence

import pandas as pd
from seqeval.metrics import classification_report as seqeval_classification_report
from seqeval.metrics import f1_score as seqeval_f1
from seqeval.metrics import precision_score as seqeval_precision
from seqeval.metrics import recall_score as seqeval_recall
from sklearn.metrics import accuracy_score, f1_score

from .data import LABELS, SentenceExample


def flatten_nested_labels(sequences: Sequence[Sequence[str]]) -> List[str]:
    return [label for sequence in sequences for label in sequence]


def validate_sequence_lengths(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
    context: str,
) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"{context}: expected {len(y_true)} sequences but received {len(y_pred)} predictions."
        )
    for index, (true_seq, pred_seq) in enumerate(zip(y_true, y_pred)):
        if len(true_seq) != len(pred_seq):
            raise ValueError(
                f"{context}: sequence {index} has {len(true_seq)} gold labels but {len(pred_seq)} predictions."
            )


def compute_entity_metrics(y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]) -> Dict[str, float]:
    validate_sequence_lengths(y_true, y_pred, "compute_entity_metrics")
    report = seqeval_classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "precision": float(seqeval_precision(y_true, y_pred)),
        "recall": float(seqeval_recall(y_true, y_pred)),
        "micro_f1": float(seqeval_f1(y_true, y_pred)),
        "ac_f1": float(report.get("AC", {}).get("f1-score", 0.0)),
        "lf_f1": float(report.get("LF", {}).get("f1-score", 0.0)),
    }


def compute_token_metrics(y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]) -> Dict[str, float]:
    validate_sequence_lengths(y_true, y_pred, "compute_token_metrics")
    y_true_flat = flatten_nested_labels(y_true)
    y_pred_flat = flatten_nested_labels(y_pred)
    return {
        "weighted_f1": float(f1_score(y_true_flat, y_pred_flat, labels=LABELS, average="weighted", zero_division=0)),
        "token_accuracy": float(accuracy_score(y_true_flat, y_pred_flat)),
    }


def merge_metric_dicts(*metric_dicts: Dict[str, float]) -> Dict[str, float]:
    merged: Dict[str, float] = {}
    for metric_dict in metric_dicts:
        merged.update(metric_dict)
    return merged


def build_prediction_dataframe(
    sentences: Sequence[SentenceExample],
    y_pred: Sequence[Sequence[str]],
    system_name: str,
) -> pd.DataFrame:
    if len(sentences) != len(y_pred):
        raise ValueError(
            f"build_prediction_dataframe: expected {len(sentences)} prediction sequences for {system_name}, got {len(y_pred)}."
        )
    rows = []
    for sent_id, (sentence, pred_labels) in enumerate(zip(sentences, y_pred)):
        if len(sentence.tokens) != len(sentence.labels):
            raise ValueError(
                f"build_prediction_dataframe: sentence {sent_id} for {system_name} has token/label length mismatch "
                f"({len(sentence.tokens)} tokens vs {len(sentence.labels)} labels)."
            )
        if len(pred_labels) != len(sentence.tokens):
            raise ValueError(
                f"build_prediction_dataframe: sentence {sent_id} for {system_name} has {len(sentence.tokens)} tokens "
                f"but {len(pred_labels)} predictions."
            )
        for token_idx, (token, gold_tag, pred_tag) in enumerate(
            zip(sentence.tokens, sentence.labels, pred_labels)
        ):
            rows.append(
                {
                    "sent_id": sent_id,
                    "token_idx": token_idx,
                    "token": token,
                    "gold_tag": gold_tag,
                    "pred_tag": pred_tag,
                    "sentence_tokens": sentence.tokens,
                    "system": system_name,
                }
            )
    return pd.DataFrame(rows)


ERROR_TAXONOMY = {
    "missed_long_form_starts": lambda gold, pred: gold == "B-LF" and pred == "O",
    "missed_long_form_continuations": lambda gold, pred: gold == "I-LF" and pred == "O",
    "false_long_form_continuations": lambda gold, pred: gold == "O" and pred == "I-LF",
    "missed_abbreviations": lambda gold, pred: gold == "B-AC" and pred == "O",
    "false_abbreviation_predictions": lambda gold, pred: gold == "O" and pred == "B-AC",
    "boundary_errors": lambda gold, pred: {gold, pred} <= {"B-LF", "I-LF"} and gold != pred,
    "wrong_entity_type_confusions": lambda gold, pred: gold != pred
    and gold in {"B-AC", "B-LF", "I-LF"}
    and pred in {"B-AC", "B-LF", "I-LF"}
    and not ({gold, pred} <= {"B-LF", "I-LF"}),
}


def summarize_error_taxonomy(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system_name, system_df in predictions.groupby("system"):
        for error_name, matcher in ERROR_TAXONOMY.items():
            count = sum(
                1 for gold, pred in zip(system_df["gold_tag"], system_df["pred_tag"]) if matcher(gold, pred)
            )
            rows.append({"system": system_name, "error_type": error_name, "count": count})
    return pd.DataFrame(rows).sort_values(["system", "count"], ascending=[True, False]).reset_index(drop=True)


def confusion_pairs(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = (
        predictions.groupby(["system", "gold_tag", "pred_tag"])
        .size()
        .reset_index(name="count")
        .sort_values(["system", "count"], ascending=[True, False])
    )
    return rows.reset_index(drop=True)
