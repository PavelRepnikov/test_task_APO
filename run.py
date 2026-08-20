#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import sys
import time
from pathlib import Path

from src.data_io import load_jsonl, resolve_data_dir, validate_inputs
from src.knowledge import extract_code_context
from src.model_setup import bootstrap_neural_venv, ensure_model, require_neural_dependencies
from src.pipeline import prepare_declarations, prepare_regulations, rank_all
from src.report import write_diagnostics
from src.validation import validate_predictions, write_predictions


LOGGER = logging.getLogger("tnved-ranker")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank TN VED regulations for declarations")
    parser.add_argument("--data", type=Path, required=True, help="Directory with input files")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/default.json"), help="JSON configuration"
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "full", "both"),
        default="both",
        help="Run lexical ranking, neural ranking, or both (default: both)",
    )
    parser.add_argument("--dense-model", type=str, default=None, help="Local embedding model path")
    parser.add_argument(
        "--cross-encoder", type=str, default=None, help="Local cross-encoder model path"
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    return config


def save_variant(
    rows: list[dict],
    diagnostics: list[dict],
    out_dir: Path,
    declaration_ids: set[str],
    regulation_ids: set[str],
) -> None:
    prediction_path = out_dir / "predictions.csv"
    write_predictions(rows, prediction_path)
    validate_predictions(prediction_path, declaration_ids, regulation_ids)
    write_diagnostics(diagnostics, out_dir)
    LOGGER.info("Wrote and validated %s", prediction_path)


def configure_full_mode(config: dict, args: argparse.Namespace, project_root: Path) -> dict:
    full_config = copy.deepcopy(config)
    setup = full_config["full_mode"]
    require_neural_dependencies()
    dense_path = Path(args.dense_model).resolve() if args.dense_model else ensure_model(
        setup["dense_model"], project_root
    )
    cross_path = Path(args.cross_encoder).resolve() if args.cross_encoder else ensure_model(
        setup["cross_encoder"], project_root
    )
    if not dense_path.exists():
        raise FileNotFoundError(f"Dense model path does not exist: {dense_path}")
    if not cross_path.exists():
        raise FileNotFoundError(f"Cross-encoder path does not exist: {cross_path}")
    full_config["models"]["dense_model_path"] = str(dense_path)
    full_config["models"]["cross_encoder_model_path"] = str(cross_path)
    return full_config


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    started = time.perf_counter()
    random.seed(42)

    config = load_config(args.config)
    project_root = Path(__file__).resolve().parent
    if args.mode in {"full", "both"}:
        setup = config["full_mode"]
        bootstrap_neural_venv(
            project_root / str(setup["requirements"]),
            project_root / str(setup.get("venv_dir", ".venv")),
            bool(setup.get("auto_install_dependencies", True)),
            Path(__file__).resolve(),
            sys.argv[1:],
        )
    data_dir = resolve_data_dir(args.data)
    if data_dir != args.data.resolve():
        LOGGER.warning("Using flat input bundle at %s because %s is incomplete", data_dir, args.data)
    declarations_raw = load_jsonl(data_dir / "declarations.jsonl")
    regulations_raw = load_jsonl(data_dir / "regulations.jsonl")
    validate_inputs(declarations_raw, regulations_raw)
    LOGGER.info("Loaded %d declarations and %d regulations", len(declarations_raw), len(regulations_raw))

    codes = [str(row["code"]) for row in regulations_raw]
    code_context = extract_code_context(data_dir / "tnved_knowledge.txt", codes)
    context_coverage = sum(bool(value) for value in code_context.values())
    LOGGER.info("Extracted TN VED hierarchy context for %d/%d codes", context_coverage, len(codes))

    declarations = prepare_declarations(declarations_raw)
    regulations = prepare_regulations(regulations_raw, code_context)
    declaration_ids = {str(row["declaration_id"]) for row in declarations_raw}
    regulation_ids = {str(row["regulation_id"]) for row in regulations_raw}
    selected_rows: list[dict] | None = None
    selected_diagnostics: list[dict] | None = None

    if args.mode in {"fast", "both"}:
        fast_started = time.perf_counter()
        fast_config = copy.deepcopy(config)
        fast_config["models"]["dense_model_path"] = None
        fast_config["models"]["cross_encoder_model_path"] = None
        rows, diagnostics = rank_all(declarations, regulations, fast_config)
        save_variant(
            rows, diagnostics, args.out / "fast", declaration_ids, regulation_ids
        )
        LOGGER.info("Fast variant completed in %.2f seconds", time.perf_counter() - fast_started)
        selected_rows, selected_diagnostics = rows, diagnostics

    if args.mode in {"full", "both"}:
        full_started = time.perf_counter()
        full_config = configure_full_mode(config, args, project_root)
        rows, diagnostics = rank_all(declarations, regulations, full_config)
        save_variant(
            rows, diagnostics, args.out / "full", declaration_ids, regulation_ids
        )
        LOGGER.info("Full variant completed in %.2f seconds", time.perf_counter() - full_started)
        selected_rows, selected_diagnostics = rows, diagnostics

    if selected_rows is None or selected_diagnostics is None:
        raise RuntimeError("No ranking variant was selected")
    # The top-level file remains compatible with the assessment contract. In
    # `both` mode it contains the full neural result; in `fast` mode the lexical one.
    save_variant(
        selected_rows, selected_diagnostics, args.out, declaration_ids, regulation_ids
    )
    LOGGER.info("Completed in %.2f seconds", time.perf_counter() - started)


if __name__ == "__main__":
    main()
