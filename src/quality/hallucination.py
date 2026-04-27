"""Hallucination detection for LLM outputs.

Detects factual hallucinations by extracting claims from model outputs
and verifying them against reference documents or knowledge bases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class Claim:
    """An extracted factual claim from model output."""

    text: str
    source_sentence: str
    claim_type: str = "factual"  # factual, numeric, entity, temporal
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "text": self.text,
            "source_sentence": self.source_sentence,
            "claim_type": self.claim_type,
            "confidence": self.confidence,
        }


@dataclass
class VerificationResult:
    """Verification result for a single claim."""

    claim: Claim
    is_supported: bool
    support_score: float  # 0 = contradicted, 0.5 = unverifiable, 1 = supported
    evidence: str = ""
    verdict: str = "unverifiable"  # supported, contradicted, unverifiable

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "claim": self.claim.to_dict(),
            "is_supported": self.is_supported,
            "support_score": self.support_score,
            "verdict": self.verdict,
            "evidence": self.evidence,
        }


@dataclass
class HallucinationScore:
    """Hallucination assessment for a single model output."""

    text: str
    claims: list[Claim] = field(default_factory=list)
    verifications: list[VerificationResult] = field(default_factory=list)

    @property
    def hallucination_rate(self) -> float:
        """Fraction of claims that are not supported."""
        if not self.verifications:
            return 0.0
        unsupported = sum(1 for v in self.verifications if not v.is_supported)
        return unsupported / len(self.verifications)

    @property
    def factual_precision(self) -> float:
        """Fraction of claims that are supported (factual precision)."""
        return 1.0 - self.hallucination_rate

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "hallucination_rate": self.hallucination_rate,
            "factual_precision": self.factual_precision,
            "num_claims": len(self.claims),
            "verifications": [v.to_dict() for v in self.verifications],
        }


@dataclass
class HallucinationResult:
    """Aggregated hallucination detection results."""

    scores: list[HallucinationScore] = field(default_factory=list)

    @property
    def mean_hallucination_rate(self) -> float:
        """Mean hallucination rate across all outputs."""
        if not self.scores:
            return 0.0
        return float(np.mean([s.hallucination_rate for s in self.scores]))

    @property
    def mean_factual_precision(self) -> float:
        """Mean factual precision across all outputs."""
        return 1.0 - self.mean_hallucination_rate

    def to_dict(self) -> dict[str, Any]:
        """Serialize results."""
        return {
            "mean_hallucination_rate": self.mean_hallucination_rate,
            "mean_factual_precision": self.mean_factual_precision,
            "total_outputs": len(self.scores),
            "total_claims": sum(len(s.claims) for s in self.scores),
        }


def extract_claims(text: str) -> list[Claim]:
    """Extract factual claims by splitting into sentences and classifying."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    claims: list[Claim] = []

    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 10:
            continue

        claim_type = _classify_claim_type(sentence)
        if claim_type:
            claims.append(Claim(
                text=sentence,
                source_sentence=sentence,
                claim_type=claim_type,
            ))

    return claims


def _classify_claim_type(sentence: str) -> str:
    """Classify claim type: temporal, numeric, entity, or factual."""
    has_number = bool(re.search(r"\d+", sentence))
    has_date = bool(re.search(
        r"\b(january|february|march|april|may|june|july|august|"
        r"september|october|november|december|\d{4})\b",
        sentence.lower(),
    ))
    has_entity = bool(re.search(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*", sentence))
    is_assertion = not sentence.endswith("?") and not sentence.startswith("I think")

    if not is_assertion:
        return ""
    if has_date:
        return "temporal"
    if has_number:
        return "numeric"
    if has_entity:
        return "entity"
    if any(w in sentence.lower() for w in ["is", "was", "are", "were", "has", "have"]):
        return "factual"
    return ""


def verify_claim_against_reference(
    claim: Claim, reference: str, threshold: float = 0.3,
) -> VerificationResult:
    """Verify a claim against a reference using word-overlap similarity."""
    claim_words = set(re.findall(r"\w+", claim.text.lower()))
    ref_words = set(re.findall(r"\w+", reference.lower()))

    if not claim_words or not ref_words:
        return VerificationResult(
            claim=claim,
            is_supported=False,
            support_score=0.5,
            verdict="unverifiable",
        )

    overlap = claim_words & ref_words
    similarity = len(overlap) / len(claim_words)

    if similarity >= threshold:
        verdict = "supported"
        is_supported = True
    elif similarity < threshold * 0.5:
        verdict = "contradicted"
        is_supported = False
    else:
        verdict = "unverifiable"
        is_supported = False

    matching_context = " ".join(sorted(overlap)[:10])
    return VerificationResult(
        claim=claim,
        is_supported=is_supported,
        support_score=similarity,
        verdict=verdict,
        evidence=matching_context,
    )


class HallucinationDetector:
    """Hallucination detector for LLM outputs.

    Extracts claims from model outputs and verifies them against
    reference documents to detect factual hallucinations.

    Args:
        claim_extractor: Custom claim extraction function.
        verification_threshold: Similarity threshold for claim support.
    """

    def __init__(
        self,
        claim_extractor: Callable[[str], list[Claim]] | None = None,
        verification_threshold: float = 0.3,
    ) -> None:
        self.claim_extractor = claim_extractor or extract_claims
        self.verification_threshold = verification_threshold

    def score_output(
        self,
        output: str,
        reference: str,
    ) -> HallucinationScore:
        """Score a single model output for hallucinations.

        Args:
            output: Model-generated text.
            reference: Reference document for verification.

        Returns:
            HallucinationScore with claim-level verification.
        """
        claims = self.claim_extractor(output)
        verifications: list[VerificationResult] = []

        for claim in claims:
            result = verify_claim_against_reference(
                claim, reference, self.verification_threshold
            )
            verifications.append(result)

        return HallucinationScore(
            text=output,
            claims=claims,
            verifications=verifications,
        )

    def evaluate_batch(
        self,
        outputs: list[str],
        references: list[str],
    ) -> HallucinationResult:
        """Evaluate a batch of outputs against references.

        Args:
            outputs: List of model-generated texts.
            references: Corresponding reference documents.

        Returns:
            HallucinationResult with aggregated scores.
        """
        result = HallucinationResult()
        for output, reference in zip(outputs, references):
            score = self.score_output(output, reference)
            result.scores.append(score)
        return result


if __name__ == "__main__":
    detector = HallucinationDetector()

    output = (
        "Paris is the capital of France. The Eiffel Tower was built in 1889. "
        "France has a population of 500 million people."
    )
    reference = (
        "Paris is the capital of France. The Eiffel Tower was completed in 1889. "
        "France has a population of approximately 67 million people."
    )

    score = detector.score_output(output, reference)
    print(f"Claims extracted: {len(score.claims)}")
    print(f"Hallucination rate: {score.hallucination_rate:.2%}")
    print(f"Factual precision: {score.factual_precision:.2%}")
    for v in score.verifications:
        print(f"  [{v.verdict}] {v.claim.text[:60]}... (score={v.support_score:.2f})")
