from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.data_io import validate_inputs
from src.lexical import BM25Index, TfidfIndex, reciprocal_rank_fusion
from src.report import MANUAL_REVIEWS, write_diagnostics
from src.text import char_features, excluded_terms, normalize_text, word_features
from src.validation import COLUMNS, validate_predictions, write_predictions


class TextTests(unittest.TestCase):
    def test_normalization_preserves_numbers_and_negation(self):
        value = normalize_text("  БЕЗ   САХАРА — 12,5% ЁМКОСТЬ ")
        self.assertEqual(value, "без сахара - 12,5% емкость")

    def test_word_features_include_transliteration_and_material_alias(self):
        features = set(word_features("Veneto, хлопок"))
        self.assertIn("@венето", features)
        self.assertIn("@material_cotton", features)

    def test_exclusion_extraction(self):
        exclusions = excluded_terms("без сахара; не дробленые; несеменного назначения")
        self.assertIn("сахара", exclusions)
        self.assertIn("дробленые", exclusions)
        self.assertIn("семенного", exclusions)


class RetrievalTests(unittest.TestCase):
    def test_tfidf_prefers_exact_product(self):
        documents = ["мебельные колеса", "полиуретановая смола", "рыбное филе"]
        index = TfidfIndex(documents, word_features)
        scores = index.score("колесо для офисной мебели")
        self.assertEqual(max(range(len(scores)), key=scores.__getitem__), 0)

    def test_char_tfidf_handles_inflection(self):
        documents = ["шарнирные валы", "сахар тростниковый"]
        index = TfidfIndex(documents, char_features)
        scores = index.score("вал с шарнирами")
        self.assertGreater(scores[0], scores[1])

    def test_bm25_and_rrf(self):
        documents = ["сыр маасдам", "сыр гауда", "моторное масло"]
        index = BM25Index(documents, word_features)
        scores = index.score("маасдам сыр")
        self.assertGreater(scores[0], scores[1])
        fused = reciprocal_rank_fusion(
            {"a": [1.0, 0.0, 0.2], "b": [0.8, 0.1, 0.0]},
            ["R1", "R2", "R3"],
            {"a": 1.0, "b": 1.0},
            rrf_k=10,
            depth=3,
        )
        self.assertEqual(max(range(3), key=fused.__getitem__), 0)


class ValidationTests(unittest.TestCase):
    def test_input_validation(self):
        declarations = [
            {"declaration_id": "D1", "G31_1": "товар", "desc_extention": ""}
        ]
        regulations = [
            {
                "regulation_id": f"R{i}",
                "code": f"{i:010d}",
                "description": "описание",
                "notes": "примечание",
                "explanation": "пояснение",
            }
            for i in range(10)
        ]
        validate_inputs(declarations, regulations)

    def test_prediction_roundtrip(self):
        rows = [
            {
                "declaration_id": "D1",
                "rank": rank,
                "regulation_id": f"R{rank}",
                "score": 1.0 / rank,
            }
            for rank in range(1, 11)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            write_predictions(rows, path)
            validate_predictions(path, {"D1"}, {f"R{i}" for i in range(1, 11)})
            with path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(csv.DictReader(handle).fieldnames, COLUMNS)


class ReportTests(unittest.TestCase):
    def test_exactly_five_manual_reviews_are_configured(self):
        self.assertEqual(len(MANUAL_REVIEWS), 5)

    def test_matches_report_contains_original_and_scored_pairs(self):
        top = [
            {
                "rank": rank,
                "regulation_id": f"R{rank}",
                "code": f"{rank:010d}",
                "description": "товар | описание",
                "score": 1.0 / rank,
                "bm25": 10.0 / rank,
                "word_tfidf": 0.5,
                "char_tfidf": 0.4,
                "dense": None,
                "cross_encoder": None,
                "matched_terms": ["товар"],
            }
            for rank in range(1, 11)
        ]
        diagnostics = [
            {
                "declaration_id": "D1",
                "text": "ОРИГИНАЛЬНЫЙ ТОВАР",
                "text_extension": "ДОПОЛНЕНИЕ",
                "margin": 0.5,
                "channel_winners": {"bm25": "R1"},
                "channel_agreement": True,
                "top": top,
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory)
            write_diagnostics(diagnostics, out_dir)
            report = (out_dir / "matches_report.md").read_text(encoding="utf-8")
            self.assertIn("**Оригинал:** ОРИГИНАЛЬНЫЙ ТОВАР", report)
            self.assertIn("**Дополнение:** ДОПОЛНЕНИЕ", report)
            self.assertIn("| 1 | **R1** — товар \\| описание |", report)
            self.assertIn("| 10 | **R10**", report)
            doubtful = (out_dir / "doubtful_examples.md").read_text(encoding="utf-8")
            self.assertIn("**Оригинал:** ОРИГИНАЛЬНЫЙ ТОВАР", doubtful)
            self.assertIn("**Дополнение:** ДОПОЛНЕНИЕ", doubtful)
            self.assertIn("| Итоговый score | BM25 |", doubtful)
            self.assertIn("| 10 | **R10** — товар \\| описание |", doubtful)


if __name__ == "__main__":
    unittest.main()
