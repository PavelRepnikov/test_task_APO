from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable


FeatureExtractor = Callable[[str], list[str]]


class TfidfIndex:
    def __init__(self, documents: list[str], extractor: FeatureExtractor):
        self.extractor = extractor
        self.size = len(documents)
        counters = [Counter(extractor(document)) for document in documents]
        document_frequency: Counter[str] = Counter()
        for counter in counters:
            document_frequency.update(counter.keys())
        self.idf = {
            term: math.log((1.0 + self.size) / (1.0 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for doc_index, counter in enumerate(counters):
            weighted = {
                term: (1.0 + math.log(frequency)) * self.idf[term]
                for term, frequency in counter.items()
            }
            norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
            for term, value in weighted.items():
                self.postings[term].append((doc_index, value / norm))

    def score(self, query: str) -> list[float]:
        counter = Counter(self.extractor(query))
        weighted = {
            term: (1.0 + math.log(frequency)) * self.idf[term]
            for term, frequency in counter.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(value * value for value in weighted.values())) or 1.0
        scores = [0.0] * self.size
        for term, value in weighted.items():
            query_weight = value / norm
            for doc_index, doc_weight in self.postings[term]:
                scores[doc_index] += query_weight * doc_weight
        return scores


class BM25Index:
    def __init__(
        self,
        documents: list[str],
        extractor: FeatureExtractor,
        k1: float = 1.5,
        b: float = 0.72,
    ):
        self.extractor = extractor
        self.k1 = k1
        self.b = b
        self.size = len(documents)
        counters = [Counter(extractor(document)) for document in documents]
        self.lengths = [sum(counter.values()) for counter in counters]
        self.avg_length = sum(self.lengths) / max(1, self.size)
        document_frequency: Counter[str] = Counter()
        for counter in counters:
            document_frequency.update(counter.keys())
        self.idf = {
            term: math.log(1.0 + (self.size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_index, counter in enumerate(counters):
            for term, frequency in counter.items():
                self.postings[term].append((doc_index, frequency))

    def score(self, query: str) -> list[float]:
        scores = [0.0] * self.size
        query_counts = Counter(self.extractor(query))
        for term, query_frequency in query_counts.items():
            if term not in self.idf:
                continue
            q_weight = min(query_frequency, 2)
            for doc_index, frequency in self.postings[term]:
                length_norm = 1.0 - self.b + self.b * self.lengths[doc_index] / self.avg_length
                contribution = self.idf[term] * (
                    frequency * (self.k1 + 1.0) / (frequency + self.k1 * length_norm)
                )
                scores[doc_index] += q_weight * contribution
        return scores


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-12:
        return [0.0] * len(values)
    return [(value - low) / (high - low) for value in values]


def stable_order(scores: list[float], ids: list[str]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))


def reciprocal_rank_fusion(
    score_tables: dict[str, list[float]],
    ids: list[str],
    weights: dict[str, float],
    rrf_k: int = 45,
    depth: int = 80,
) -> list[float]:
    fused = [0.0] * len(ids)
    for name, scores in score_tables.items():
        weight = weights.get(name, 1.0)
        for rank, index in enumerate(stable_order(scores, ids)[:depth], start=1):
            fused[index] += weight / (rrf_k + rank)
    return fused
