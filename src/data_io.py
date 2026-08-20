from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DECLARATION_FILES = ("declarations.jsonl", "regulations.jsonl", "tnved_knowledge.txt")


def resolve_data_dir(requested: Path) -> Path:
    """Resolve the input directory, supporting the flat assessment bundle layout."""
    requested = requested.resolve()
    if all((requested / name).is_file() for name in DECLARATION_FILES):
        return requested

    cwd = Path.cwd().resolve()
    if all((cwd / name).is_file() for name in DECLARATION_FILES):
        return cwd

    missing = [name for name in DECLARATION_FILES if not (requested / name).is_file()]
    raise FileNotFoundError(
        f"Missing input files in {requested}: {', '.join(missing)}. "
        "Expected declarations.jsonl, regulations.jsonl, and tnved_knowledge.txt."
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object in {path}:{line_number}")
            rows.append(value)
    if not rows:
        raise ValueError(f"Input file is empty: {path}")
    return rows


def validate_inputs(
    declarations: list[dict[str, Any]], regulations: list[dict[str, Any]]
) -> None:
    declaration_required = {"declaration_id", "G31_1", "desc_extention"}
    regulation_required = {
        "regulation_id",
        "code",
        "description",
        "notes",
        "explanation",
    }
    for i, row in enumerate(declarations, start=1):
        missing = declaration_required - row.keys()
        if missing:
            raise ValueError(f"Declaration row {i} misses fields: {sorted(missing)}")
    for i, row in enumerate(regulations, start=1):
        missing = regulation_required - row.keys()
        if missing:
            raise ValueError(f"Regulation row {i} misses fields: {sorted(missing)}")
        code = str(row["code"])
        if len(code) != 10 or not code.isdigit():
            raise ValueError(f"Invalid ten-digit code at regulation row {i}: {code!r}")

    declaration_ids = [str(row["declaration_id"]) for row in declarations]
    regulation_ids = [str(row["regulation_id"]) for row in regulations]
    if len(set(declaration_ids)) != len(declaration_ids):
        raise ValueError("declaration_id values must be unique")
    if len(set(regulation_ids)) != len(regulation_ids):
        raise ValueError("regulation_id values must be unique")
    if len(regulations) < 10:
        raise ValueError("At least ten regulations are required to produce top-10")
