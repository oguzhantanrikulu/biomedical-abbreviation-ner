from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd
from datasets import DatasetDict, load_dataset

LABELS = ["O", "B-AC", "B-LF", "I-LF"]


@dataclass
class SentenceExample:
    tokens: List[str]
    pos_tags: List[str]
    labels: List[str]


def sentence_string(example: SentenceExample | dict) -> str:
    tokens = example.tokens if isinstance(example, SentenceExample) else example["tokens"]
    return " ".join(tokens)


def sentence_token_key(example: SentenceExample | dict) -> Tuple[str, ...]:
    tokens = example.tokens if isinstance(example, SentenceExample) else example["tokens"]
    return tuple(tokens)


def sentence_full_key(example: SentenceExample | dict) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    tokens = example.tokens if isinstance(example, SentenceExample) else example["tokens"]
    labels = example.labels if isinstance(example, SentenceExample) else example["ner_tags"]
    return tuple(tokens), tuple(labels)


def load_plod_dataset(cache_dir: str | None = None) -> DatasetDict:
    return load_dataset("surrey-nlp/PLOD-CW-25", cache_dir=cache_dir)


def dataset_split_to_sentences(split) -> List[SentenceExample]:
    sentences: List[SentenceExample] = []
    for row in split:
        sentences.append(
            SentenceExample(
                tokens=list(row["tokens"]),
                pos_tags=list(row["pos_tags"]),
                labels=list(row["ner_tags"]),
            )
        )
    return sentences


def dataset_to_sentence_map(dataset: DatasetDict, smoke_test: bool = False) -> Dict[str, List[SentenceExample]]:
    limits = {"train": 200, "validation": 40, "test": 40} if smoke_test else {}
    sentence_map: Dict[str, List[SentenceExample]] = {}
    for split_name, split in dataset.items():
        if smoke_test:
            split = split.select(range(min(len(split), limits[split_name])))
        sentence_map[split_name] = dataset_split_to_sentences(split)
    return sentence_map


def iter_all_tokens(sentences: Sequence[SentenceExample]):
    for sent_id, sentence in enumerate(sentences):
        for token_idx, (token, pos_tag, label) in enumerate(
            zip(sentence.tokens, sentence.pos_tags, sentence.labels)
        ):
            yield sent_id, token_idx, token, pos_tag, label


def summarize_dataset(dataset: DatasetDict) -> pd.DataFrame:
    rows = []
    for split_name, split in dataset.items():
        label_counter = Counter()
        pos_counter = Counter()
        abbreviation_counter = Counter()
        lengths: List[int] = []
        for row in split:
            tokens = row["tokens"]
            labels = row["ner_tags"]
            pos_tags = row["pos_tags"]
            lengths.append(len(tokens))
            label_counter.update(labels)
            pos_counter.update(pos_tags)
            for token, label in zip(tokens, labels):
                if label == "B-AC":
                    abbreviation_counter[token] += 1
        rows.append(
            {
                "split": split_name,
                "num_sentences": len(split),
                "num_tokens": sum(lengths),
                "avg_sentence_length": round(sum(lengths) / max(len(lengths), 1), 2),
                "max_sentence_length": max(lengths),
                "label_distribution": dict(label_counter),
                "top_pos_tags": dict(pos_counter.most_common(10)),
                "top_abbreviations": dict(abbreviation_counter.most_common(10)),
            }
        )
    return pd.DataFrame(rows)


def dataset_summary_rows(dataset: DatasetDict) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for split_name, split in dataset.items():
        lengths = [len(row["tokens"]) for row in split]
        total_tokens = sum(lengths)
        rows.append(
            {
                "category": "split",
                "split": split_name,
                "key": "num_sentences",
                "count": len(split),
                "proportion": None,
            }
        )
        rows.append(
            {
                "category": "split",
                "split": split_name,
                "key": "num_tokens",
                "count": total_tokens,
                "proportion": None,
            }
        )
        rows.append(
            {
                "category": "split",
                "split": split_name,
                "key": "avg_sentence_length",
                "count": round(total_tokens / max(len(split), 1), 2),
                "proportion": None,
            }
        )
        label_counter = Counter(label for row in split for label in row["ner_tags"])
        pos_counter = Counter(pos for row in split for pos in row["pos_tags"])
        total_labels = sum(label_counter.values())
        for label, count in label_counter.items():
            rows.append(
                {
                    "category": "label",
                    "split": split_name,
                    "key": label,
                    "count": count,
                    "proportion": round(count / total_labels, 6),
                }
            )
        for pos, count in pos_counter.most_common(15):
            rows.append(
                {
                    "category": "pos",
                    "split": split_name,
                    "key": pos,
                    "count": count,
                    "proportion": round(count / total_tokens, 6),
                }
            )
    return pd.DataFrame(rows)


def sentence_map_to_records(sentence_map: Dict[str, Sequence[SentenceExample]]) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for split_name, sentences in sentence_map.items():
        for sent_id, sentence in enumerate(sentences):
            records.append(
                {
                    "split": split_name,
                    "sentence_id": sent_id,
                    "tokens": sentence.tokens,
                    "pos_tags": sentence.pos_tags,
                    "labels": sentence.labels,
                }
            )
    return records


def audit_dataset_overlap(dataset: DatasetDict) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_rows: Dict[str, List[dict]] = {split_name: [row for row in split] for split_name, split in dataset.items()}
    token_maps: Dict[str, Dict[Tuple[str, ...], List[int]]] = {}
    full_maps: Dict[str, Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[int]]] = {}
    summary_rows: List[Dict[str, object]] = []
    example_rows: List[Dict[str, object]] = []

    for split_name, rows in split_rows.items():
        token_map: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        full_map: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[int]] = defaultdict(list)
        for row_idx, row in enumerate(rows):
            token_map[sentence_token_key(row)].append(row_idx)
            full_map[sentence_full_key(row)].append(row_idx)
        token_maps[split_name] = dict(token_map)
        full_maps[split_name] = dict(full_map)

        summary_rows.extend(
            [
                {
                    "audit_group": "split_summary",
                    "split_a": split_name,
                    "split_b": None,
                    "key_type": "sentence_string",
                    "metric": "total_rows",
                    "count": len(rows),
                },
                {
                    "audit_group": "split_summary",
                    "split_a": split_name,
                    "split_b": None,
                    "key_type": "sentence_string",
                    "metric": "unique_sentence_strings",
                    "count": len(token_map),
                },
                {
                    "audit_group": "split_summary",
                    "split_a": split_name,
                    "split_b": None,
                    "key_type": "sentence_string",
                    "metric": "within_split_duplicate_rows",
                    "count": len(rows) - len(token_map),
                },
                {
                    "audit_group": "split_summary",
                    "split_a": split_name,
                    "split_b": None,
                    "key_type": "full_example",
                    "metric": "unique_full_examples",
                    "count": len(full_map),
                },
                {
                    "audit_group": "split_summary",
                    "split_a": split_name,
                    "split_b": None,
                    "key_type": "full_example",
                    "metric": "within_split_duplicate_full_rows",
                    "count": len(rows) - len(full_map),
                },
            ]
        )

        for token_key, row_indices in token_map.items():
            if len(row_indices) > 1:
                row = rows[row_indices[0]]
                example_rows.append(
                    {
                        "audit_group": "within_split_duplicate",
                        "split_a": split_name,
                        "split_b": None,
                        "key_type": "sentence_string",
                        "text": sentence_string(row),
                        "labels": " ".join(row["ner_tags"]),
                        "row_indices_a": ",".join(str(idx) for idx in row_indices),
                        "row_indices_b": None,
                    }
                )

    split_pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    for split_a, split_b in split_pairs:
        token_overlap = set(token_maps[split_a]) & set(token_maps[split_b])
        full_overlap = set(full_maps[split_a]) & set(full_maps[split_b])
        summary_rows.extend(
            [
                {
                    "audit_group": "cross_split_overlap",
                    "split_a": split_a,
                    "split_b": split_b,
                    "key_type": "sentence_string",
                    "metric": "exact_token_string_overlap",
                    "count": len(token_overlap),
                },
                {
                    "audit_group": "cross_split_overlap",
                    "split_a": split_a,
                    "split_b": split_b,
                    "key_type": "full_example",
                    "metric": "exact_full_example_overlap",
                    "count": len(full_overlap),
                },
            ]
        )

        for token_key in sorted(token_overlap):
            row_a = split_rows[split_a][token_maps[split_a][token_key][0]]
            row_b = split_rows[split_b][token_maps[split_b][token_key][0]]
            example_rows.append(
                {
                    "audit_group": "cross_split_overlap",
                    "split_a": split_a,
                    "split_b": split_b,
                    "key_type": "sentence_string",
                    "text": " ".join(token_key),
                    "labels": f"{split_a}: {' '.join(row_a['ner_tags'])} | {split_b}: {' '.join(row_b['ner_tags'])}",
                    "row_indices_a": ",".join(str(idx) for idx in token_maps[split_a][token_key]),
                    "row_indices_b": ",".join(str(idx) for idx in token_maps[split_b][token_key]),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(example_rows)


def decontaminate_train_sentences(
    sentence_map: Dict[str, Sequence[SentenceExample]],
) -> tuple[Dict[str, List[SentenceExample]], Dict[str, int]]:
    train_sentences = list(sentence_map["train"])
    validation_keys = {sentence_full_key(sentence) for sentence in sentence_map["validation"]}
    test_keys = {sentence_full_key(sentence) for sentence in sentence_map["test"]}
    blocked_keys = validation_keys | test_keys

    seen_train_keys = set()
    cleaned_train: List[SentenceExample] = []
    removed_duplicates = 0
    removed_cross_split = 0

    for sentence in train_sentences:
        full_key = sentence_full_key(sentence)
        if full_key in seen_train_keys:
            removed_duplicates += 1
            continue
        seen_train_keys.add(full_key)
        if full_key in blocked_keys:
            removed_cross_split += 1
            continue
        cleaned_train.append(sentence)

    cleaned_map = {
        "train": cleaned_train,
        "validation": list(sentence_map["validation"]),
        "test": list(sentence_map["test"]),
    }
    metadata = {
        "original_train_rows": len(train_sentences),
        "decontaminated_train_rows": len(cleaned_train),
        "removed_within_train_duplicates": removed_duplicates,
        "removed_cross_split_overlaps": removed_cross_split,
    }
    return cleaned_map, metadata
