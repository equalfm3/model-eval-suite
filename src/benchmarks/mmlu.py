"""MMLU (Massive Multitask Language Understanding) benchmark.

Evaluates broad knowledge across 57 subjects using multiple-choice questions.
Supports few-shot prompting and per-subject accuracy breakdown.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np


MMLU_SUBJECTS: list[str] = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "management", "marketing", "medical_genetics",
    "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
]

CHOICE_LABELS: list[str] = ["A", "B", "C", "D"]


@dataclass
class MMLUQuestion:
    """A single MMLU multiple-choice question."""

    question: str
    choices: list[str]
    answer_index: int
    subject: str

    @property
    def answer_label(self) -> str:
        """Return the letter label (A-D) for the correct answer."""
        return CHOICE_LABELS[self.answer_index]

    def format_prompt(self, few_shot_examples: list[MMLUQuestion] | None = None) -> str:
        """Format the question as a prompt string with optional few-shot examples.

        Args:
            few_shot_examples: Optional list of example questions for few-shot prompting.

        Returns:
            Formatted prompt string.
        """
        parts: list[str] = []
        if few_shot_examples:
            for ex in few_shot_examples:
                parts.append(_format_single_question(ex, include_answer=True))
                parts.append("")
        parts.append(_format_single_question(self, include_answer=False))
        return "\n".join(parts)


def _format_single_question(q: MMLUQuestion, include_answer: bool = False) -> str:
    """Format a single question with choices.

    Args:
        q: The question to format.
        include_answer: Whether to append the answer.

    Returns:
        Formatted question string.
    """
    lines = [f"Question: {q.question}"]
    for i, choice in enumerate(q.choices):
        lines.append(f"  {CHOICE_LABELS[i]}. {choice}")
    if include_answer:
        lines.append(f"Answer: {q.answer_label}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


@dataclass
class MMLUResult:
    """Results from an MMLU evaluation run."""

    subject_scores: dict[str, float] = field(default_factory=dict)
    subject_counts: dict[str, int] = field(default_factory=dict)
    predictions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def overall_accuracy(self) -> float:
        """Compute macro-averaged accuracy across subjects."""
        if not self.subject_scores:
            return 0.0
        return float(np.mean(list(self.subject_scores.values())))

    @property
    def total_questions(self) -> int:
        """Total number of questions evaluated."""
        return sum(self.subject_counts.values())

    def to_dict(self) -> dict[str, Any]:
        """Serialize results to a dictionary."""
        return {
            "overall_accuracy": self.overall_accuracy,
            "total_questions": self.total_questions,
            "subject_scores": self.subject_scores,
            "subject_counts": self.subject_counts,
        }


class MMLUBenchmark:
    """MMLU benchmark evaluator.

    Evaluates a model's knowledge across multiple subjects using
    multiple-choice questions with optional few-shot prompting.

    Args:
        num_few_shot: Number of few-shot examples to include in prompts.
        subjects: Optional subset of subjects to evaluate. Defaults to all.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        num_few_shot: int = 5,
        subjects: list[str] | None = None,
        seed: int = 42,
    ) -> None:
        self.num_few_shot = num_few_shot
        self.subjects = subjects or MMLU_SUBJECTS
        self.seed = seed
        self._rng = random.Random(seed)

    def load_questions(self, data_path: Path) -> dict[str, list[MMLUQuestion]]:
        """Load MMLU questions from a JSONL file organized by subject.

        Args:
            data_path: Path to JSONL file with question data.

        Returns:
            Dictionary mapping subject names to lists of questions.
        """
        questions: dict[str, list[MMLUQuestion]] = {}
        if not data_path.exists():
            return questions
        with open(data_path, "r") as f:
            for line in f:
                row = json.loads(line.strip())
                subj = row["subject"]
                if subj not in self.subjects:
                    continue
                q = MMLUQuestion(
                    question=row["question"],
                    choices=row["choices"],
                    answer_index=row["answer"],
                    subject=subj,
                )
                questions.setdefault(subj, []).append(q)
        return questions

    def generate_synthetic_questions(
        self, num_per_subject: int = 10
    ) -> dict[str, list[MMLUQuestion]]:
        """Generate synthetic MMLU-style questions for demonstration.

        Args:
            num_per_subject: Number of questions to generate per subject.

        Returns:
            Dictionary mapping subjects to synthetic questions.
        """
        questions: dict[str, list[MMLUQuestion]] = {}
        for subj in self.subjects[:5]:
            subj_questions: list[MMLUQuestion] = []
            for i in range(num_per_subject):
                answer_idx = self._rng.randint(0, 3)
                q = MMLUQuestion(
                    question=f"Sample {subj} question {i + 1}: What is the correct answer?",
                    choices=[f"Option {c} for {subj}" for c in CHOICE_LABELS],
                    answer_index=answer_idx,
                    subject=subj,
                )
                subj_questions.append(q)
            questions[subj] = subj_questions
        return questions

    def evaluate(
        self,
        predict_fn: Any,
        questions: dict[str, list[MMLUQuestion]],
    ) -> MMLUResult:
        """Run MMLU evaluation using a prediction function.

        Args:
            predict_fn: Callable that takes a prompt string and returns a
                predicted answer label (A, B, C, or D).
            questions: Dictionary mapping subjects to question lists.

        Returns:
            MMLUResult with per-subject and overall scores.
        """
        result = MMLUResult()
        for subject, subj_questions in questions.items():
            few_shot_pool = subj_questions[: self.num_few_shot]
            eval_questions = subj_questions[self.num_few_shot :]
            if not eval_questions:
                eval_questions = subj_questions
                few_shot_pool = []

            correct = 0
            for q in eval_questions:
                prompt = q.format_prompt(few_shot_pool if few_shot_pool else None)
                prediction = predict_fn(prompt)
                pred_label = _parse_answer(prediction)
                is_correct = pred_label == q.answer_label
                if is_correct:
                    correct += 1
                result.predictions.append({
                    "subject": subject,
                    "question": q.question,
                    "predicted": pred_label,
                    "correct": q.answer_label,
                    "is_correct": is_correct,
                })

            accuracy = correct / len(eval_questions) if eval_questions else 0.0
            result.subject_scores[subject] = accuracy
            result.subject_counts[subject] = len(eval_questions)

        return result


def _parse_answer(response: str) -> str:
    """Extract an answer label from a model response.

    Args:
        response: Raw model response string.

    Returns:
        Parsed answer label (A, B, C, or D), or empty string if unparseable.
    """
    response = response.strip().upper()
    for label in CHOICE_LABELS:
        if response.startswith(label):
            return label
    for label in CHOICE_LABELS:
        if label in response:
            return label
    return ""


if __name__ == "__main__":
    bench = MMLUBenchmark(num_few_shot=2, subjects=MMLU_SUBJECTS[:3])
    questions = bench.generate_synthetic_questions(num_per_subject=8)
    print(f"Generated questions for {len(questions)} subjects")

    def dummy_predict(prompt: str) -> str:
        return random.choice(CHOICE_LABELS)

    result = bench.evaluate(dummy_predict, questions)
    print(f"Overall accuracy: {result.overall_accuracy:.2%}")
    for subj, score in result.subject_scores.items():
        print(f"  {subj}: {score:.2%} ({result.subject_counts[subj]} questions)")
