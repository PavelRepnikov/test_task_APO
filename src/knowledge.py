from __future__ import annotations

import re
from pathlib import Path

from .text import normalize_text


NODE_RE = re.compile(r"^\s*(\d{2,10})\s*\|\s*(.+?)\s*$")


def extract_code_context(path: Path, codes: list[str]) -> dict[str, str]:
    """Extract hierarchy labels for exact codes and all available code prefixes."""
    wanted_prefixes = {code[:length] for code in codes for length in range(2, 11)}
    labels: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = NODE_RE.match(line)
            if not match:
                continue
            node_code, label = match.groups()
            if node_code in wanted_prefixes and node_code not in labels:
                labels[node_code] = normalize_text(label.replace("[", " ").replace("]", " "))

    contexts: dict[str, str] = {}
    for code in codes:
        parts: list[str] = []
        seen: set[str] = set()
        for length in range(2, 11):
            label = labels.get(code[:length])
            if label and label not in seen:
                parts.append(label)
                seen.add(label)
        contexts[code] = " ".join(parts)
    return contexts
