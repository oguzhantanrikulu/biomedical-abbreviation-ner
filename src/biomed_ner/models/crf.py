from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import sklearn_crfsuite

from ..data import SentenceExample
from ..features import featurize_sentence


@dataclass
class CRFConfig:
    feature_mode: str = "rich"
    algorithm: str = "lbfgs"
    c1: float = 0.1
    c2: float = 0.1
    max_iterations: int = 200
    all_possible_transitions: bool = True


def _prepare_xy(sentences: Sequence[SentenceExample], feature_mode: str):
    x_data = [featurize_sentence(sentence.tokens, sentence.pos_tags, feature_mode) for sentence in sentences]
    y_data = [sentence.labels for sentence in sentences]
    return x_data, y_data


def train_crf(sentences: Sequence[SentenceExample], config: CRFConfig):
    x_train, y_train = _prepare_xy(sentences, config.feature_mode)
    params = {
        "algorithm": config.algorithm,
        "max_iterations": config.max_iterations,
        "all_possible_transitions": config.all_possible_transitions,
    }
    if config.algorithm == "lbfgs":
        params["c1"] = config.c1
        params["c2"] = config.c2
    elif config.algorithm == "l2sgd":
        params["c2"] = config.c2
    model = sklearn_crfsuite.CRF(**params)
    model.fit(x_train, y_train)
    return model


def predict_crf(model, sentences: Sequence[SentenceExample], feature_mode: str) -> List[List[str]]:
    x_data, _ = _prepare_xy(sentences, feature_mode)
    return model.predict(x_data)
