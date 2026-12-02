from __future__ import annotations

from typing import Dict, List, Sequence


def word_shape(token: str) -> str:
    chars = []
    for char in token:
        if char.isupper():
            chars.append("X")
        elif char.islower():
            chars.append("x")
        elif char.isdigit():
            chars.append("d")
        else:
            chars.append(char)
    return "".join(chars)


def _boundary_features(index: int, length: int) -> Dict[str, object]:
    return {
        "BOS": index == 0,
        "EOS": index == length - 1,
    }


def basic_token_features(tokens: Sequence[str], pos_tags: Sequence[str], index: int) -> Dict[str, object]:
    token = tokens[index]
    feats: Dict[str, object] = {
        "token.lower": token.lower(),
        "token.isupper": token.isupper(),
        "token.istitle": token.istitle(),
        "token.isdigit": token.isdigit(),
        "token.prefix1": token[:1],
        "token.prefix2": token[:2],
        "token.suffix2": token[-2:],
        "token.suffix3": token[-3:],
        "token.shape": word_shape(token),
        "token.len": len(token),
        "pos": pos_tags[index],
    }
    feats.update(_boundary_features(index, len(tokens)))
    return feats


def rich_token_features(tokens: Sequence[str], pos_tags: Sequence[str], index: int) -> Dict[str, object]:
    feats = basic_token_features(tokens, pos_tags, index)
    token = tokens[index]
    prev_token = tokens[index - 1] if index > 0 else "<BOS>"
    next_token = tokens[index + 1] if index + 1 < len(tokens) else "<EOS>"
    prev_pos = pos_tags[index - 1] if index > 0 else "<BOS>"
    next_pos = pos_tags[index + 1] if index + 1 < len(tokens) else "<EOS>"

    feats.update(
        {
            "token.has_hyphen": "-" in token,
            "token.has_slash": "/" in token,
            "token.has_digit": any(char.isdigit() for char in token),
            "prev.lower": prev_token.lower(),
            "next.lower": next_token.lower(),
            "prev.pos": prev_pos,
            "next.pos": next_pos,
            "bigram.prev_curr": f"{prev_token.lower()}|{token.lower()}",
            "bigram.curr_next": f"{token.lower()}|{next_token.lower()}",
            "trigram.pos": f"{prev_pos}|{pos_tags[index]}|{next_pos}",
            "prev.shape": word_shape(prev_token),
            "next.shape": word_shape(next_token),
        }
    )
    return feats


def featurize_sentence(
    tokens: Sequence[str],
    pos_tags: Sequence[str],
    feature_mode: str = "rich",
) -> List[Dict[str, object]]:
    if len(tokens) != len(pos_tags):
        raise ValueError("Token and POS-tag lengths differ.")
    if feature_mode not in {"basic", "rich"}:
        raise ValueError("feature_mode must be basic or rich.")
    feature_fn = rich_token_features if feature_mode == "rich" else basic_token_features
    return [feature_fn(tokens, pos_tags, idx) for idx in range(len(tokens))]

