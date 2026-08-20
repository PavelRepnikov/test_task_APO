from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Iterable


TOKEN_RE = re.compile(r"[a-zа-я0-9]+(?:[.,][0-9]+)?(?:[-/][a-zа-я0-9]+)*", re.I)
SPACE_RE = re.compile(r"\s+")
NUMBER_RE = re.compile(r"(?<![a-zа-я])\d+(?:[.,]\d+)?", re.I)

# Conservative suffix removal. Character n-grams retain the original surface form,
# so mistakes here cannot erase information from the complete ensemble.
RUSSIAN_SUFFIXES = tuple(
    sorted(
        {
            "иями", "ями", "ами", "его", "ого", "ему", "ому", "ими", "ыми",
            "иях", "ах", "ях", "ов", "ев", "ей", "ий", "ый", "ой", "ая",
            "яя", "ое", "ее", "ые", "ие", "ую", "юю", "ом", "ем", "ам",
            "ям", "ы", "и", "а", "я", "у", "ю", "е", "о",
        },
        key=len,
        reverse=True,
    )
)

LOW_INFORMATION = {
    "товар", "товары", "прочий", "прочие", "прочая", "прочее", "прочих",
    "включая", "например", "также", "иной", "иные", "данный", "виде",
}

LATIN_TO_CYRILLIC = str.maketrans(
    {
        "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф",
        "g": "г", "h": "х", "i": "и", "j": "ж", "k": "к", "l": "л",
        "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
        "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс",
        "y": "и", "z": "з",
    }
)


def semantic_aliases(token: str) -> set[str]:
    """Small, general normalization layer for common customs terminology."""
    aliases: set[str] = set()
    if token.isascii() and token.isalpha() and len(token) >= 3:
        aliases.add(token.translate(LATIN_TO_CYRILLIC))
    prefix_aliases = {
        "хлопок": "material_cotton",
        "хлопков": "material_cotton",
        "хлопчатобумаж": "material_cotton",
        "полиэстер": "material_polyester",
        "полиэфир": "material_polyester",
        "заморож": "state_frozen",
        "морожен": "state_frozen",
        "охлажд": "state_chilled",
        "недроблен": "state_not_ground",
        "немолот": "state_not_ground",
        "свеж": "state_fresh",
        "гус": "product_goose",
    }
    for prefix, alias in prefix_aliases.items():
        if token.startswith(prefix):
            aliases.add(alias)
    return aliases


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = jsonish_text(value)
    text = unicodedata.normalize("NFKC", str(value)).lower().replace("ё", "е")
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    return SPACE_RE.sub(" ", text).strip()


def jsonish_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(jsonish_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(jsonish_text(item) for item in value)
    return str(value)


def surface_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def light_stem(token: str) -> str:
    if not token.isalpha() or not re.search(r"[а-я]", token) or len(token) < 4:
        return token
    for suffix in RUSSIAN_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def word_features(text: str, include_bigrams: bool = True) -> list[str]:
    tokens = surface_tokens(text)
    features = list(tokens)
    features.extend(f"~{light_stem(token)}" for token in tokens if len(token) >= 3)
    for token in tokens:
        features.extend(f"@{alias}" for alias in semantic_aliases(token))
    if include_bigrams:
        features.extend(f"{a}__{b}" for a, b in zip(tokens, tokens[1:]))
    return features


def char_features(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    features: list[str] = []
    raw_tokens = surface_tokens(text)
    expanded_tokens = raw_tokens + [
        alias for token in raw_tokens for alias in semantic_aliases(token)
    ]
    for token in expanded_tokens:
        padded = f" {token} "
        for n in range(min_n, max_n + 1):
            if len(padded) >= n:
                features.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return features


def numbers(text: str) -> set[str]:
    return {match.replace(",", ".") for match in NUMBER_RE.findall(normalize_text(text))}


def phrase_after_markers(text: str, markers: Iterable[str], width: int = 5) -> set[str]:
    tokens = surface_tokens(text)
    found: set[str] = set()
    marker_set = set(markers)
    for i, token in enumerate(tokens):
        if token in marker_set:
            found.update(
                part for part in tokens[i + 1 : i + 1 + width]
                if len(part) >= 3 and part not in LOW_INFORMATION
            )
    return found


def excluded_terms(text: str) -> set[str]:
    normalized = normalize_text(text)
    result: set[str] = set()
    patterns = (
        r"\bбез\s+([^;,.]{2,60})",
        r"\bне\s+содержит\s+([^;,.]{2,60})",
        r"\bне\s+предназначен[аоы]?\s+для\s+([^;,.]{2,60})",
        r"\bне\s+([a-zа-я][a-zа-я-]{3,})",
    )
    for pattern in patterns:
        for match in re.findall(pattern, normalized):
            result.update(token for token in surface_tokens(match)[:5] if len(token) >= 4)
    # Product descriptions frequently use attached "не-" forms such as
    # "несеменного" and "нелегированная". Treat the positive stem as excluded.
    for token in surface_tokens(normalized):
        if token.startswith("не") and len(token) >= 8:
            result.add(token[2:])
    return result


def weighted_jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def counter_cosine(left: Counter[str], right: Counter[str]) -> float:
    common = left.keys() & right.keys()
    numerator = sum(left[key] * right[key] for key in common)
    left_norm = sum(value * value for value in left.values()) ** 0.5
    right_norm = sum(value * value for value in right.values()) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)
