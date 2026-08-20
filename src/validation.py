from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any


COLUMNS = ["declaration_id", "rank", "regulation_id", "score"]


def write_predictions(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            rendered = dict(row)
            rendered["score"] = f"{float(row['score']):.12f}"
            writer.writerow(rendered)


def validate_predictions(
    path: Path,
    declaration_ids: set[str],
    regulation_ids: set[str],
) -> None:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Expected CSV columns {COLUMNS}, got {reader.fieldnames}")
        rows = list(reader)

    expected_rows = len(declaration_ids) * 10
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} prediction rows, got {len(rows)}")

    grouped: dict[str, list[tuple[int, str, float]]] = {}
    for line_number, row in enumerate(rows, start=2):
        declaration_id = row["declaration_id"]
        regulation_id = row["regulation_id"]
        if declaration_id not in declaration_ids:
            raise ValueError(f"Unknown declaration_id at line {line_number}: {declaration_id}")
        if regulation_id not in regulation_ids:
            raise ValueError(f"Unknown regulation_id at line {line_number}: {regulation_id}")
        try:
            rank = int(row["rank"])
            score = float(row["score"])
        except ValueError as exc:
            raise ValueError(f"Invalid rank or score at line {line_number}") from exc
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score at line {line_number}")
        grouped.setdefault(declaration_id, []).append((rank, regulation_id, score))

    if set(grouped) != declaration_ids:
        missing = declaration_ids - grouped.keys()
        raise ValueError(f"Missing declarations: {sorted(missing)}")
    for declaration_id, values in grouped.items():
        if len(values) != 10:
            raise ValueError(f"{declaration_id} has {len(values)} rows instead of 10")
        if {rank for rank, _, _ in values} != set(range(1, 11)):
            raise ValueError(f"{declaration_id} does not have ranks 1..10 exactly once")
        if len({regulation_id for _, regulation_id, _ in values}) != 10:
            raise ValueError(f"{declaration_id} has duplicate regulations")
        ordered = sorted(values)
        if any(left[2] < right[2] for left, right in zip(ordered, ordered[1:])):
            raise ValueError(f"Scores are not non-increasing for {declaration_id}")
