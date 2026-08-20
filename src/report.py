from __future__ import annotations

import json
from pathlib import Path
from typing import Any


AUTOMATIC_DOUBTFUL_COUNT = 15

# This is deliberately separate from the automatic uncertainty ranking. These
# five notes are a manual, data-specific review of visible classification rules.
MANUAL_REVIEWS: dict[str, dict[str, str]] = {
    "D0002": {
        "expected": "R0126",
        "opinion": (
            "Наиболее логичный вариант — R0126. R0124 требует более 0,5 об.% спирта, "
            "но в декларации указано 0,10 об.%. R0125 также не подходит: сахарозы 12% "
            "и глюкозы 6%, то есть оба значения выше указанных в регуляции порогов 5%."
        ),
        "cause": (
            "Модели хорошо распознали тему «основа для напитка», но итоговый ranking "
            "не применил числовые границы как обязательные условия."
        ),
        "improvement": (
            "Извлекать пары «показатель–значение–единица», понимать операторы больше/меньше "
            "и жёстко штрафовать кандидата при нарушении порога."
        ),
    },
    "D0025": {
        "expected": "R0047",
        "opinion": (
            "R0047 выглядит правильным: товар прямо назван несеменным, а всхожесть "
            "инактивирована. R0046 относится к семенному хлопчатнику и противоречит этим признакам."
        ),
        "cause": (
            "Малый margin объясняется почти полным совпадением названия товара у соседних "
            "позиций; различие заключено в одном отрицании и назначении."
        ),
        "improvement": (
            "Повысить вес отрицаний «несеменной» и признаков назначения, а противоречащую "
            "семенную позицию штрафовать до объединения score."
        ),
    },
    "D0048": {
        "expected": "R0243",
        "opinion": (
            "R0243 выглядит правильным: рабочий объём 450 см³ больше 325 см³, а мощность "
            "40 кВт больше 30 кВт. R0242 ограничен мощностью не более 30 кВт."
        ),
        "cause": (
            "Соседние регуляции имеют почти одинаковый текст и отличаются только числовой границей, "
            "поэтому семантические и лексические оценки получились почти равными."
        ),
        "improvement": (
            "Добавить проверку диапазонов объёма и мощности до reranking и повышать score "
            "только кандидату, удовлетворяющему всем числовым условиям."
        ),
    },
    "D0102": {
        "expected": "R0355",
        "opinion": (
            "R0355 — очевидно наиболее подходящая позиция: товар является подлинным офортом "
            "1898 года и имеет возраст 128 лет. Упоминание бумаги не превращает произведение "
            "искусства в блокнот или канцелярское изделие."
        ),
        "cause": (
            "Общий признак материала «бумага» получил слишком большой вес, а признаки "
            "«подлинный офорт» и «старше 100 лет» не стали обязательными."
        ),
        "improvement": (
            "Распознавать тип художественного объекта и возраст как структурные поля; точное "
            "совпадение «офорт → гравюра/эстамп» должно перекрывать общий материал."
        ),
    },
    "D0057": {
        "expected": "R0225",
        "opinion": (
            "R0225 выглядит правильным общим вариантом. Декларация явно говорит, что труба "
            "не предназначена для H2S и низкотемпературных соединительных деталей, поэтому "
            "специальные R0223 и R0224 противоречат исходному тексту."
        ),
        "cause": (
            "Ranking увидел сильные совпадения H2S, диаметра и назначения, но недостаточно "
            "учёл область действия отрицания «не предназначена»."
        ),
        "improvement": (
            "Извлекать целиком отрицаемые признаки и применять жёсткий conflict penalty к "
            "регуляциям, которые требуют явно исключённое условие."
        ),
    },
}


def _markdown_cell(value: Any) -> str:
    """Make arbitrary source text safe inside a Markdown table cell."""
    if value is None:
        return "—"
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("|", "\\|").replace("\n", "<br>").strip()
    return text or "—"


def _score(value: Any) -> str:
    return "—" if value is None else f"{float(value):.6f}"


def _append_top_table(lines: list[str], top: list[dict[str, Any]]) -> None:
    """Append the common detailed ranking table used by both Markdown reports."""
    lines.extend(
        [
            "| Ранг | Ближайшая регуляция | Код ТН ВЭД | Итоговый score | BM25 | Word TF-IDF | Char TF-IDF | Dense | Cross-encoder | Совпавшие слова |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for item in top:
        regulation = (
            f"**{_markdown_cell(item['regulation_id'])}** — "
            f"{_markdown_cell(item['description'])}"
        )
        matched = ", ".join(item.get("matched_terms", [])) or "—"
        lines.append(
            f"| {item['rank']} | {regulation} | {_markdown_cell(item['code'])} | "
            f"{_score(item['score'])} | {_score(item.get('bm25'))} | "
            f"{_score(item.get('word_tfidf'))} | {_score(item.get('char_tfidf'))} | "
            f"{_score(item.get('dense'))} | {_score(item.get('cross_encoder'))} | "
            f"{_markdown_cell(matched)} |"
        )


def write_matches_report(diagnostics: list[dict[str, Any]], out_dir: Path) -> None:
    """Render the JSONL diagnostics as a human-readable top-pairs report."""
    lines = [
        "# Интерпретация найденных пар",
        "",
        "Для каждой исходной декларации ниже показаны десять наиболее близких регуляций. "
        "Итоговый score используется для порядка внутри одной декларации и не является "
        "вероятностью. BM25, dense и cross-encoder имеют разные шкалы, поэтому их сырые "
        "значения нельзя напрямую сравнивать друг с другом.",
        "",
    ]
    for row in diagnostics:
        lines.extend(
            [
                f"## {_markdown_cell(row['declaration_id'])}",
                "",
                f"**Оригинал:** {_markdown_cell(row['text'])}",
                "",
            ]
        )
        if row.get("text_extension"):
            lines.extend(
                [
                    f"**Дополнение:** {_markdown_cell(row['text_extension'])}",
                    "",
                ]
            )
        lines.extend(
            [
                f"**Разница top-1 / top-2:** {_score(row['margin'])}",
                "",
            ]
        )
        _append_top_table(lines, row["top"])
        lines.append("")

    (out_dir / "matches_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_manual_review(diagnostics: list[dict[str, Any]], out_dir: Path) -> None:
    """Write exactly five curated reviews, independently of automatic selection."""
    by_id = {row["declaration_id"]: row for row in diagnostics}
    selected = [(declaration_id, MANUAL_REVIEWS[declaration_id], by_id[declaration_id])
                for declaration_id in MANUAL_REVIEWS if declaration_id in by_id]

    lines = [
        "# Ручной разбор пяти примеров",
        "",
        "Это отдельное экспертное мнение по видимым описаниям и условиям регуляций, "
        "а не автоматическая оценка и не сверка со скрытой разметкой.",
        "",
    ]
    for number, (declaration_id, review, row) in enumerate(selected, start=1):
        actual = row["top"][0]["regulation_id"]
        verdict = "вероятно корректный top-1" if actual == review["expected"] else "вероятная ошибка top-1"
        lines.extend(
            [
                f"## {number}. {declaration_id} — {verdict}",
                "",
                f"**Оригинал:** {_markdown_cell(row['text'])}",
                "",
            ]
        )
        if row.get("text_extension"):
            lines.extend([f"**Дополнение:** {_markdown_cell(row['text_extension'])}", ""])
        lines.extend(
            [
                f"**Фактический top-1:** {actual}",
                "",
                f"**Наиболее вероятный вариант по ручному разбору:** {review['expected']}",
                "",
                f"**Мнение:** {review['opinion']}",
                "",
                f"**Почему возникла ошибка или неопределённость:** {review['cause']}",
                "",
                f"**Что улучшить:** {review['improvement']}",
                "",
            ]
        )
        _append_top_table(lines, row["top"])
        lines.append("")

    (out_dir / "manual_error_review.md").write_text("\n".join(lines), encoding="utf-8")


def write_diagnostics(diagnostics: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_path = out_dir / "ranking_debug.jsonl"
    with debug_path.open("w", encoding="utf-8") as handle:
        for row in diagnostics:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_matches_report(diagnostics, out_dir)
    write_manual_review(diagnostics, out_dir)

    doubtful = sorted(
        diagnostics,
        key=lambda row: (
            row["channel_agreement"],
            row["margin"],
            row["declaration_id"],
        ),
    )[:AUTOMATIC_DOUBTFUL_COUNT]
    lines = [
        f"# {AUTOMATIC_DOUBTFUL_COUNT} автоматически выбранных сомнительных примеров",
        "",
        "Примеры выбраны автоматически: сначала случаи, где retrieval-каналы не согласны, "
        "затем декларации с минимальной разницей между первым и вторым итоговыми score. "
        "Скрытые ответы неизвестны, поэтому это анализ неопределённости, а не утверждение об ошибке.",
        "",
    ]
    for number, row in enumerate(doubtful, start=1):
        lines.extend(
            [
                f"## {number}. {row['declaration_id']}",
                "",
                f"**Оригинал:** {_markdown_cell(row['text'])}",
                "",
            ]
        )
        if row.get("text_extension"):
            lines.extend(
                [
                    f"**Дополнение:** {_markdown_cell(row['text_extension'])}",
                    "",
                ]
            )
        lines.extend(
            [
                f"**Разница top-1 / top-2:** {_score(row['margin'])}",
                "",
                "**Победители отдельных каналов:** "
                + ", ".join(f"{key}={value}" for key, value in row["channel_winners"].items()),
                "",
            ]
        )
        _append_top_table(lines, row["top"])
        first, second = row["top"][0], row["top"][1]
        lines.extend(
            [
                "",
                f"Система выбрала **{first['regulation_id']}** по совместному итоговому "
                f"score всех активных каналов ранжирования. "
                f"Ближайшая альтернатива — **{second['regulation_id']}**.",
                "",
                "Случай сомнителен из-за малого разрыва либо расхождения независимых каналов. "
                "Возможное улучшение: доменный cross-encoder, более точное извлечение состава, "
                "назначения и числовых ограничений, а также честная размеченная валидация.",
                "",
            ]
        )
    (out_dir / "doubtful_examples.md").write_text("\n".join(lines), encoding="utf-8")
