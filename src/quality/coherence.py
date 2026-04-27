"""Output coherence scoring for LLM-generated text.

Measures structural and semantic coherence of model outputs using
sentence-level similarity, topic consistency, and discourse analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class CoherenceScore:
    """Coherence assessment for a single text."""

    text: str
    sentence_similarity: float = 0.0
    topic_consistency: float = 0.0
    structural_score: float = 0.0
    repetition_penalty: float = 0.0

    @property
    def overall_score(self) -> float:
        """Weighted overall coherence score in [0, 1]."""
        raw = (
            0.35 * self.sentence_similarity
            + 0.30 * self.topic_consistency
            + 0.25 * self.structural_score
            + 0.10 * (1.0 - self.repetition_penalty)
        )
        return max(0.0, min(1.0, raw))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "overall_score": self.overall_score,
            "sentence_similarity": self.sentence_similarity,
            "topic_consistency": self.topic_consistency,
            "structural_score": self.structural_score,
            "repetition_penalty": self.repetition_penalty,
        }


@dataclass
class CoherenceResult:
    """Aggregated coherence evaluation results."""

    scores: list[CoherenceScore] = field(default_factory=list)

    @property
    def mean_coherence(self) -> float:
        """Mean overall coherence score."""
        if not self.scores:
            return 0.0
        return float(np.mean([s.overall_score for s in self.scores]))

    def to_dict(self) -> dict[str, Any]:
        """Serialize results."""
        return {
            "mean_coherence": self.mean_coherence,
            "total_texts": len(self.scores),
            "component_means": {
                "sentence_similarity": float(np.mean(
                    [s.sentence_similarity for s in self.scores]
                )) if self.scores else 0.0,
                "topic_consistency": float(np.mean(
                    [s.topic_consistency for s in self.scores]
                )) if self.scores else 0.0,
                "structural_score": float(np.mean(
                    [s.structural_score for s in self.scores]
                )) if self.scores else 0.0,
            },
        }


def split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 5]


def word_set(text: str) -> set[str]:
    """Extract a set of lowercase words from text."""
    return set(re.findall(r"\w+", text.lower()))


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute Jaccard similarity between two word sets."""
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def compute_sentence_similarity(sentences: list[str]) -> float:
    """Compute average adjacent sentence similarity."""
    if len(sentences) < 2:
        return 1.0
    similarities: list[float] = []
    for i in range(len(sentences) - 1):
        sim = jaccard_similarity(word_set(sentences[i]), word_set(sentences[i + 1]))
        similarities.append(sim)
    return float(np.mean(similarities))


def compute_topic_consistency(sentences: list[str]) -> float:
    """Compute topic consistency across the full text."""
    if len(sentences) < 2:
        return 1.0
    all_words = set()
    for s in sentences:
        all_words.update(word_set(s))

    consistencies: list[float] = []
    for s in sentences:
        s_words = word_set(s)
        if s_words:
            overlap = len(s_words & all_words) / len(s_words)
            consistencies.append(overlap)

    return float(np.mean(consistencies)) if consistencies else 0.0


def compute_structural_score(text: str) -> float:
    """Score structural quality: sentence length variation and punctuation."""
    sentences = split_sentences(text)
    if not sentences:
        return 0.0

    scores: list[float] = []

    # Sentence length variation (moderate variation is good)
    lengths = [len(s.split()) for s in sentences]
    if len(lengths) > 1:
        cv = float(np.std(lengths) / (np.mean(lengths) + 1e-10))
        length_score = min(1.0, cv / 0.5) if cv < 1.0 else max(0.0, 2.0 - cv)
        scores.append(length_score)

    # Proper punctuation
    punct_count = sum(1 for s in sentences if re.search(r"[.!?]$", s))
    scores.append(punct_count / len(sentences))

    # Reasonable sentence length (5-40 words)
    reasonable = sum(1 for l in lengths if 5 <= l <= 40)
    scores.append(reasonable / len(lengths))

    return float(np.mean(scores)) if scores else 0.0


def compute_repetition_penalty(text: str) -> float:
    """Compute repetition penalty via trigram and sentence duplication."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < 10:
        return 0.0

    # Trigram repetition
    trigrams: list[str] = []
    for i in range(len(words) - 2):
        trigrams.append(" ".join(words[i : i + 3]))

    if not trigrams:
        return 0.0

    unique_ratio = len(set(trigrams)) / len(trigrams)
    repetition = 1.0 - unique_ratio

    # Sentence-level repetition
    sentences = split_sentences(text)
    if len(sentences) > 1:
        unique_sentences = len(set(s.lower().strip() for s in sentences))
        sent_repetition = 1.0 - (unique_sentences / len(sentences))
        repetition = max(repetition, sent_repetition)

    return min(1.0, repetition)


class CoherenceScorer:
    """Coherence scorer for evaluating LLM output quality.

    Combines sentence-level similarity, topic consistency, structural
    analysis, and repetition detection.

    Args:
        min_sentences: Minimum sentences for meaningful analysis.
    """

    def __init__(self, min_sentences: int = 2) -> None:
        self.min_sentences = min_sentences

    def score_text(self, text: str) -> CoherenceScore:
        """Score a single text for coherence.

        Args:
            text: Text to evaluate.

        Returns:
            CoherenceScore with component scores.
        """
        sentences = split_sentences(text)

        if len(sentences) < self.min_sentences:
            return CoherenceScore(
                text=text,
                sentence_similarity=1.0,
                topic_consistency=1.0,
                structural_score=0.5,
                repetition_penalty=0.0,
            )

        return CoherenceScore(
            text=text,
            sentence_similarity=compute_sentence_similarity(sentences),
            topic_consistency=compute_topic_consistency(sentences),
            structural_score=compute_structural_score(text),
            repetition_penalty=compute_repetition_penalty(text),
        )

    def evaluate_batch(self, texts: list[str]) -> CoherenceResult:
        """Evaluate coherence for a batch of texts.

        Args:
            texts: List of texts to evaluate.

        Returns:
            CoherenceResult with aggregated scores.
        """
        result = CoherenceResult()
        for text in texts:
            score = self.score_text(text)
            result.scores.append(score)
        return result


if __name__ == "__main__":
    scorer = CoherenceScorer()

    coherent_text = (
        "Machine learning models learn patterns from data. "
        "These patterns enable predictions on new inputs. "
        "The training process optimizes model parameters. "
        "Evaluation metrics measure prediction quality."
    )
    incoherent_text = (
        "The cat sat on the mat. "
        "Quantum physics describes subatomic particles. "
        "Pizza is best served hot. "
        "The stock market closed higher today."
    )

    for label, text in [("Coherent", coherent_text), ("Incoherent", incoherent_text)]:
        score = scorer.score_text(text)
        print(f"\n{label} text:")
        print(f"  Overall: {score.overall_score:.3f}")
        print(f"  Sentence similarity: {score.sentence_similarity:.3f}")
        print(f"  Topic consistency: {score.topic_consistency:.3f}")
        print(f"  Structural: {score.structural_score:.3f}")
        print(f"  Repetition penalty: {score.repetition_penalty:.3f}")
