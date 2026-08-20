from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .lexical import BM25Index, TfidfIndex, minmax, reciprocal_rank_fusion, stable_order
from .neural import cross_encoder_scores, dense_scores
from .text import (
    LOW_INFORMATION,
    char_features,
    excluded_terms,
    light_stem,
    normalize_text,
    numbers,
    phrase_after_markers,
    surface_tokens,
    weighted_jaccard,
    word_features,
)


@dataclass(frozen=True)
class PreparedDeclaration:
    declaration_id: str
    original_main: str
    original_extension: str
    main: str
    extension: str
    head: str
    full: str


@dataclass(frozen=True)
class PreparedRegulation:
    regulation_id: str
    code: str
    description: str
    notes: str
    explanation: str
    knowledge: str
    lexical_document: str
    focused_document: str


def prepare_declarations(rows: list[dict[str, Any]]) -> list[PreparedDeclaration]:
    prepared: list[PreparedDeclaration] = []
    for row in rows:
        original_main = str(row.get("G31_1") or "").strip()
        original_extension = str(row.get("desc_extention") or "").strip()
        main = normalize_text(original_main)
        extension = normalize_text(original_extension)
        head = main.split(",", 1)[0].split(":", 1)[0]
        head = " ".join(surface_tokens(head)[:14])
        full = " ".join(part for part in (main, main, extension) if part)
        prepared.append(
            PreparedDeclaration(
                declaration_id=str(row["declaration_id"]),
                original_main=original_main,
                original_extension=original_extension,
                main=main,
                extension=extension,
                head=head,
                full=full,
            )
        )
    return prepared


def prepare_regulations(
    rows: list[dict[str, Any]], code_context: dict[str, str]
) -> list[PreparedRegulation]:
    prepared: list[PreparedRegulation] = []
    for row in rows:
        code = str(row["code"])
        description = normalize_text(row["description"])
        notes = normalize_text(row["notes"])
        explanation = normalize_text(row["explanation"])
        knowledge = normalize_text(code_context.get(code, ""))
        # Explicit field weighting prevents long generic notes from drowning out
        # the short discriminative description.
        lexical_document = " ".join(
            part
            for part in (
                description,
                description,
                description,
                explanation,
                explanation,
                knowledge,
            )
            if part
        )
        focused_document = " ".join(
            part for part in (description, description, explanation, knowledge) if part
        )
        prepared.append(
            PreparedRegulation(
                regulation_id=str(row["regulation_id"]),
                code=code,
                description=description,
                notes=notes,
                explanation=explanation,
                knowledge=knowledge,
                lexical_document=lexical_document,
                focused_document=focused_document,
            )
        )
    return prepared


def structural_score(query: PreparedDeclaration, regulation: PreparedRegulation) -> float:
    query_tokens = {
        light_stem(token)
        for token in surface_tokens(query.full)
        if len(token) >= 4 and token not in LOW_INFORMATION and not token.isdigit()
    }
    description_tokens = {
        light_stem(token)
        for token in surface_tokens(regulation.focused_document)
        if len(token) >= 4 and token not in LOW_INFORMATION and not token.isdigit()
    }
    coverage = len(query_tokens & description_tokens) / max(1, len(query_tokens))

    query_purpose = phrase_after_markers(query.full, {"для", "предназначен", "предназначена"})
    regulation_purpose = phrase_after_markers(
        regulation.focused_document, {"для", "предназначен", "предназначена"}
    )
    purpose = weighted_jaccard(query_purpose, regulation_purpose)
    purpose_mismatch = (
        1.0 if query_purpose and regulation_purpose and not (query_purpose & regulation_purpose) else 0.0
    )

    query_material = phrase_after_markers(query.full, {"из", "состав"}, width=4)
    regulation_material = phrase_after_markers(
        regulation.focused_document, {"из", "состав"}, width=4
    )
    material = weighted_jaccard(query_material, regulation_material)

    query_numbers = numbers(query.full)
    regulation_numbers = numbers(regulation.focused_document)
    numeric = len(query_numbers & regulation_numbers) / max(1, len(query_numbers))

    excluded = {light_stem(term) for term in excluded_terms(query.full)}
    conflict_matches = excluded & description_tokens

    # Detect positive/negative compound pairs such as проводной/беспроводной.
    query_surface = set(surface_tokens(query.full))
    regulation_surface = set(surface_tokens(regulation.focused_document))
    polarity_conflicts = 0
    for token in regulation_surface:
        if token.startswith(("без", "бес")) and len(token) >= 8:
            remainder = token[3:]
            polarity_conflicts += int(any(light_stem(q) == light_stem(remainder) for q in query_surface))
    conflict = min(1.0, len(conflict_matches) / max(1, len(excluded)) + polarity_conflicts)
    return (
        0.55 * coverage
        + 0.20 * purpose
        + 0.15 * material
        + 0.10 * numeric
        - 0.60 * conflict
        - 0.15 * purpose_mismatch
    )


def _matched_terms(query: str, document: str, limit: int = 12) -> list[str]:
    query_terms = {
        token for token in surface_tokens(query)
        if len(token) >= 4 and token not in LOW_INFORMATION and not token.isdigit()
    }
    document_terms = set(surface_tokens(document))
    return sorted(query_terms & document_terms, key=lambda value: (-len(value), value))[:limit]


def rank_all(
    declarations: list[PreparedDeclaration],
    regulations: list[PreparedRegulation],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ids = [regulation.regulation_id for regulation in regulations]
    lexical_documents = [regulation.lexical_document for regulation in regulations]
    focused_documents = [regulation.focused_document for regulation in regulations]

    bm25 = BM25Index(
        lexical_documents,
        lambda value: word_features(value, include_bigrams=False),
        k1=float(config["bm25"]["k1"]),
        b=float(config["bm25"]["b"]),
    )
    # These precision channels index titles only; explanations and hierarchy are
    # retained in the separate contextual channels below.
    title_documents = [regulation.description for regulation in regulations]
    head_index = BM25Index(
        title_documents,
        lambda value: word_features(value, include_bigrams=False),
        k1=1.35,
        b=0.65,
    )
    word_index = TfidfIndex(title_documents, word_features)
    char_index = TfidfIndex(
        title_documents,
        lambda value: char_features(
            value,
            min_n=int(config["char_tfidf"]["min_n"]),
            max_n=int(config["char_tfidf"]["max_n"]),
        ),
    )
    knowledge_index = TfidfIndex(
        [f"{regulation.description} {regulation.knowledge}" for regulation in regulations],
        word_features,
    )

    dense_matrix = dense_scores(
        [declaration.full for declaration in declarations],
        focused_documents,
        config["models"].get("dense_model_path"),
        int(config["models"]["batch_size"]),
        str(config["models"].get("dense_query_prefix", "")),
        str(config["models"].get("dense_document_prefix", "")),
    )

    output_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    retrieval_weights = dict(config["retrieval_weights"])
    final_weights = dict(config["final_weights"])
    candidate_depth = min(int(config["candidate_depth"]), len(regulations))
    rrf_depth = min(int(config["rrf_depth"]), len(regulations))

    for query_index, declaration in enumerate(declarations):
        tables: dict[str, list[float]] = {
            "head": head_index.score(declaration.head),
            "bm25": bm25.score(declaration.full),
            "word": word_index.score(declaration.full),
            "char": char_index.score(declaration.full),
            "knowledge": knowledge_index.score(declaration.full),
        }
        if dense_matrix is not None:
            tables["dense"] = dense_matrix[query_index]

        fused = reciprocal_rank_fusion(
            tables,
            ids,
            retrieval_weights,
            rrf_k=int(config["rrf_k"]),
            depth=rrf_depth,
        )
        candidates: set[int] = set(stable_order(fused, ids)[:candidate_depth])
        per_channel_depth = min(int(config["per_channel_depth"]), len(regulations))
        for scores in tables.values():
            candidates.update(stable_order(scores, ids)[:per_channel_depth])

        normalized = {name: minmax(scores) for name, scores in tables.items()}
        fused_normalized = minmax(fused)
        structures = [structural_score(declaration, regulation) for regulation in regulations]
        structure_normalized = minmax(structures)

        final_scores = [float("-inf")] * len(regulations)
        for index in candidates:
            score = final_weights.get("rrf", 0.0) * fused_normalized[index]
            score += final_weights.get("structure", 0.0) * structure_normalized[index]
            for name, values in normalized.items():
                score += final_weights.get(name, 0.0) * values[index]
            final_scores[index] = score

        candidate_order = stable_order(final_scores, ids)[:candidate_depth]
        cross_values = cross_encoder_scores(
            declaration.full,
            [focused_documents[index] for index in candidate_order],
            config["models"].get("cross_encoder_model_path"),
            int(config["models"]["batch_size"]),
        )
        cross_by_index: dict[int, float] = {}
        if cross_values is not None:
            cross_normalized = minmax(cross_values)
            cross_weight = float(config["models"]["cross_encoder_weight"])
            for local_index, regulation_index in enumerate(candidate_order):
                cross_by_index[regulation_index] = cross_values[local_index]
                final_scores[regulation_index] = (
                    (1.0 - cross_weight) * final_scores[regulation_index]
                    + cross_weight * cross_normalized[local_index]
                )

        order = stable_order(final_scores, ids)
        top = [index for index in order if final_scores[index] != float("-inf")][:10]
        if len(top) != 10:
            raise RuntimeError(f"Could not create top-10 for {declaration.declaration_id}")

        details: list[dict[str, Any]] = []
        for rank, index in enumerate(top, start=1):
            score = float(final_scores[index])
            output_rows.append(
                {
                    "declaration_id": declaration.declaration_id,
                    "rank": rank,
                    "regulation_id": regulations[index].regulation_id,
                    "score": score,
                }
            )
            details.append(
                {
                    "rank": rank,
                    "regulation_id": regulations[index].regulation_id,
                    "code": regulations[index].code,
                    "description": regulations[index].description,
                    "score": score,
                    "bm25": tables["bm25"][index],
                    "word_tfidf": tables["word"][index],
                    "char_tfidf": tables["char"][index],
                    "knowledge_tfidf": tables["knowledge"][index],
                    "dense": tables.get("dense", [None] * len(regulations))[index],
                    "cross_encoder": cross_by_index.get(index),
                    "rrf": fused[index],
                    "structure": structures[index],
                    "matched_terms": _matched_terms(
                        declaration.full, regulations[index].focused_document
                    ),
                }
            )
        margin = details[0]["score"] - details[1]["score"]
        channel_winners = {
            name: ids[stable_order(scores, ids)[0]] for name, scores in tables.items()
        }
        diagnostics.append(
            {
                "declaration_id": declaration.declaration_id,
                "text": declaration.original_main,
                "text_extension": declaration.original_extension,
                "margin": margin,
                "channel_winners": channel_winners,
                "channel_agreement": len(set(channel_winners.values())) == 1,
                "top": details,
            }
        )

    return output_rows, diagnostics
