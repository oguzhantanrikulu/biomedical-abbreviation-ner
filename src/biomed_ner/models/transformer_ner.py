from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from datasets import Dataset
from seqeval.metrics import classification_report as seqeval_classification_report
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    get_linear_schedule_with_warmup,
)

from ..data import LABELS, SentenceExample


@dataclass
class TransformerConfig:
    model_name: str
    optimizer_name: str = "adamw"
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    max_length: int = 512
    fp16: bool = False
    seed: int = 42
    early_stopping_patience: int = 2
    require_cuda: bool = True


def _dataset_from_sentences(sentences: Sequence[SentenceExample]) -> Dataset:
    return Dataset.from_dict(
        {
            "tokens": [sentence.tokens for sentence in sentences],
            "labels": [sentence.labels for sentence in sentences],
        }
    )


def _tokenize_dataset(dataset: Dataset, tokenizer, label_to_id: Dict[str, int], max_length: int) -> Dataset:
    def tokenize_batch(batch):
        tokenized = tokenizer(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )
        aligned_labels = []
        for batch_index, labels in enumerate(batch["labels"]):
            word_ids = tokenized.word_ids(batch_index=batch_index)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label_to_id[labels[word_idx]])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            aligned_labels.append(label_ids)
        tokenized["labels"] = aligned_labels
        return tokenized

    return dataset.map(tokenize_batch, batched=True)


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []
    for pred_row, label_row in zip(predictions, labels):
        true_seq: List[str] = []
        pred_seq: List[str] = []
        for pred_id, label_id in zip(pred_row, label_row):
            if label_id == -100:
                continue
            true_seq.append(LABELS[int(label_id)])
            pred_seq.append(LABELS[int(pred_id)])
        y_true.append(true_seq)
        y_pred.append(pred_seq)
    report = seqeval_classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "ac_f1": float(report.get("AC", {}).get("f1-score", 0.0)),
        "lf_f1": float(report.get("LF", {}).get("f1-score", 0.0)),
    }


def train_transformer(
    train_sentences: Sequence[SentenceExample],
    val_sentences: Sequence[SentenceExample],
    config: TransformerConfig,
    output_dir: Path,
):
    if config.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for transformer experiments. Re-run with --allow-cpu to override.")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        add_prefix_space=config.model_name.startswith("roberta"),
    )
    label_to_id = {label: idx for idx, label in enumerate(LABELS)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    train_dataset = _tokenize_dataset(
        _dataset_from_sentences(train_sentences), tokenizer, label_to_id, config.max_length
    )
    val_dataset = _tokenize_dataset(_dataset_from_sentences(val_sentences), tokenizer, label_to_id, config.max_length)

    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        num_labels=len(LABELS),
        id2label=id_to_label,
        label2id=label_to_id,
    )

    optim_name = "adamw_torch"
    if config.optimizer_name == "adafactor":
        optim_name = "adafactor"

    args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        warmup_ratio=config.warmup_ratio,
        fp16=config.fp16 and torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=config.seed,
        data_seed=config.seed,
        optim=optim_name,
        report_to=[],
    )

    optimizer = None
    scheduler = None
    if config.optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)
        total_steps = int(
            np.ceil(len(train_dataset) / max(config.per_device_train_batch_size, 1))
        ) * config.num_train_epochs
        warmup_steps = int(total_steps * config.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    callbacks = []
    if config.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience))

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=callbacks,
        optimizers=(optimizer, scheduler),
    )
    trainer.train()
    return trainer, tokenizer


def predict_transformer(
    trainer: Trainer,
    tokenizer,
    sentences: Sequence[SentenceExample],
    model_name: str,
    max_length: int,
) -> List[List[str]]:
    label_to_id = {label: idx for idx, label in enumerate(LABELS)}
    dataset = _tokenize_dataset(_dataset_from_sentences(sentences), tokenizer, label_to_id, max_length)
    predictions = trainer.predict(dataset)
    pred_ids = np.argmax(predictions.predictions, axis=-1)
    y_pred: List[List[str]] = []
    for pred_row, label_row in zip(pred_ids, predictions.label_ids):
        sequence = [LABELS[int(pred)] for pred, gold in zip(pred_row, label_row) if gold != -100]
        y_pred.append(sequence)
    return y_pred
