from __future__ import annotations

from pathlib import Path


def dense_scores(
    queries: list[str],
    documents: list[str],
    model_path: str | None,
    batch_size: int,
    query_prefix: str = "",
    document_prefix: str = "",
) -> list[list[float]] | None:
    if not model_path:
        return None
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Local dense model does not exist: {path}")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required when dense_model_path is configured"
        ) from exc

    model = SentenceTransformer(str(path), local_files_only=True)
    query_vectors = model.encode(
        [f"{query_prefix}{query}" for query in queries],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    document_vectors = model.encode(
        [f"{document_prefix}{document}" for document in documents],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    matrix = query_vectors @ document_vectors.T
    return [[float(value) for value in row] for row in matrix]


def cross_encoder_scores(
    query: str,
    documents: list[str],
    model_path: str | None,
    batch_size: int,
) -> list[float] | None:
    if not model_path:
        return None
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Local cross-encoder model does not exist: {path}")
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required when cross_encoder_model_path is configured"
        ) from exc
    model = _get_cross_encoder(str(path))
    values = model.predict(
        [(query, document) for document in documents],
        batch_size=batch_size,
        show_progress_bar=False,
    )
    return [float(value) for value in values]


_CROSS_ENCODERS: dict[str, object] = {}


def _get_cross_encoder(path: str):
    if path not in _CROSS_ENCODERS:
        from sentence_transformers import CrossEncoder

        _CROSS_ENCODERS[path] = CrossEncoder(path, local_files_only=True)
    return _CROSS_ENCODERS[path]
