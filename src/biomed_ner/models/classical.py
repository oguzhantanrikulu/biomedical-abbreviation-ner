from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from sklearn.feature_extraction import DictVectorizer
from sklearn.svm import LinearSVC

from ..data import SentenceExample
from ..features import featurize_sentence


@dataclass
class LinearSVCConfig:
    feature_mode: str = "rich"
    class_weight: str | None = "balanced"
    max_iter: int = 8000
    dual: bool = "auto"
    random_state: int = 42


def _flatten_sentences(sentences: Sequence[SentenceExample], feature_mode: str):
    feature_dicts: List[Dict[str, object]] = []
    labels: List[str] = []
    lengths: List[int] = []
    for sentence in sentences:
        sent_features = featurize_sentence(sentence.tokens, sentence.pos_tags, feature_mode)
        feature_dicts.extend(sent_features)
        labels.extend(sentence.labels)
        lengths.append(len(sentence.tokens))
    return feature_dicts, labels, lengths


def train_linear_svc(sentences: Sequence[SentenceExample], config: LinearSVCConfig):
    feature_dicts, labels, _ = _flatten_sentences(sentences, config.feature_mode)
    vectorizer = DictVectorizer(sparse=True)
    x_train = vectorizer.fit_transform(feature_dicts)
    model = LinearSVC(
        class_weight=config.class_weight,
        max_iter=config.max_iter,
        dual=config.dual,
        random_state=config.random_state,
    )
    model.fit(x_train, labels)
    return model, vectorizer


def predict_linear_svc(model, vectorizer: DictVectorizer, sentences: Sequence[SentenceExample], feature_mode: str) -> List[List[str]]:
    feature_dicts, _, lengths = _flatten_sentences(sentences, feature_mode)
    x_data = vectorizer.transform(feature_dicts)
    flat_preds = model.predict(x_data)
    predictions: List[List[str]] = []
    cursor = 0
    for length in lengths:
        predictions.append(list(flat_preds[cursor : cursor + length]))
        cursor += length
    return predictions

