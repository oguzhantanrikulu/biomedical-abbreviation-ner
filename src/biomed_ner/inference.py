"""The demo uses the same token/POS contract as the trained CRF."""
from __future__ import annotations

from .features import featurize_sentence


def demo_features(tokenized_text: str, pos_tag_text: str, feature_mode: str = "rich"):
    tokens = tokenized_text.strip().split()
    pos_tags = pos_tag_text.strip().split()
    if not tokens:
        raise ValueError("Enter whitespace-separated tokens.")
    if not pos_tags:
        raise ValueError(
            "Provide one POS tag per token in the dataset's tag scheme. "
            "The benchmark model was trained with supplied POS tags; substituting X would change its inputs."
        )
    return tokens, featurize_sentence(tokens, pos_tags, feature_mode)
