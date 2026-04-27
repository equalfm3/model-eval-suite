"""GSM8K math reasoning benchmark.

Evaluates LLM mathematical reasoning using grade-school math word problems
with chain-of-thought prompting and answer extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class MathProblem:
    """A single GSM8K math word problem."""

    problem_id: str
    question: str
    answer: float
    solution_steps: str = ""

    def format_prompt(
        self,
        few_shot_examples: list[MathProblem] | None = None,
        chain_of_thought: bool = True,
    ) -> str:
        """Format the problem as a generation prompt.

        Args:
            few_shot_examples: Optional examples for few-shot prompting.
            chain_of_thought: Whether to include CoT instruction.

        Returns:
            Formatted prompt string.
        """
        parts: list[str] = []
        if chain_of_thought:
            parts.append("Solve the following math problem step by step.")
            parts.append("Show your work, then give the final answer as a number.\n")

        if few_shot_examples:
            for ex in few_shot_examples:
                parts.append(f"Q: {ex.question}")
                if ex.solution_steps:
                    parts.append(f"A: {ex.solution_steps}")
                parts.append(f"The answer is {ex.answer}\n")

        parts.append(f"Q: {ex.question}" if not few_shot_examples else f"Q: {self.question}")
        if not few_shot_examples:
            parts[len(parts) - 1] = f"Q: {self.question}"
        parts.append("A:")
        return "\n".join(parts)


def extract_numeric_answer(response: str) -> float | None:
    """Extract a numeric answer from a model response.

    Looks for patterns like 'the answer is X', '#### X', or the last
    number in the response.

    Args:
        response: Raw model response string.

    Returns:
        Extracted numeric answer, or None if not found.
    """
    patterns = [
        r"the answer is\s*\$?\s*([\-\d,]+\.?\d*)",
        r"####\s*([\-\d,]+\.?\d*)",
        r"=\s*([\-\d,]+\.?\d*)\s*$",
        r"final answer[:\s]*([\-\d,]+\.?\d*)",
    ]
    for pattern in patterns:
        match = re.search(pattern, response.lower())
        if match:
            num_str = match.group(1).replace(",", "")
            try:
                return float(num_str)
            except ValueError:
                continue

    numbers = re.findall(r"([\-]?\d+\.?\d*)", response)
    if numbers:
        try:
            return float(numbers[-1])
        except ValueError:
            pass
    return None


def check_answer(predicted: float | None, expected: float, tolerance: float = 1e-3) -> bool:
    """Check if a predicted answer matches the expected answer.

    Args:
        predicted: Predicted numeric answer.
        expected: Expected correct answer.
        tolerance: Absolute tolerance for floating-point comparison.

    Returns:
        True if the answer is correct within tolerance.
    """
    if predicted is None:
        return False
    return abs(predicted - expected) < tolerance


@dataclass
class GSM8KResult:
    """Aggregated results from GSM8K evaluation."""

    accuracy: float = 0.0
    total_problems: int = 0
    correct_count: int = 0
    extraction_failures: int = 0
    per_problem: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize results."""
        return {
            "accuracy": self.accuracy,
            "total_problems": self.total_problems,
            "correct_count": self.correct_count,
            "extraction_failures": self.extraction_failures,
        }


class GSM8KBenchmark:
    """GSM8K math reasoning benchmark evaluator.

    Evaluates mathematical reasoning using grade-school word problems
    with chain-of-thought prompting.

    Args:
        num_few_shot: Number of few-shot examples.
        chain_of_thought: Whether to use chain-of-thought prompting.
        tolerance: Numeric answer tolerance.
    """

    def __init__(
        self,
        num_few_shot: int = 4,
        chain_of_thought: bool = True,
        tolerance: float = 1e-3,
    ) -> None:
        self.num_few_shot = num_few_shot
        self.chain_of_thought = chain_of_thought
        self.tolerance = tolerance

    def generate_sample_problems(self) -> list[MathProblem]:
        """Generate sample GSM8K-style problems for demonstration.

        Returns:
            List of sample math problems.
        """
        return [
            MathProblem(
                problem_id="gsm8k_001",
                question=(
                    "Janet has 3 apples. She buys 5 more apples from the store. "
                    "She gives 2 apples to her friend. How many apples does Janet have now?"
                ),
                answer=6.0,
                solution_steps="Janet starts with 3 apples. She buys 5 more: 3 + 5 = 8. "
                "She gives away 2: 8 - 2 = 6.",
            ),
            MathProblem(
                problem_id="gsm8k_002",
                question=(
                    "A store sells notebooks for $4 each. Tom buys 3 notebooks and "
                    "pays with a $20 bill. How much change does Tom receive?"
                ),
                answer=8.0,
                solution_steps="3 notebooks at $4 each: 3 × 4 = $12. "
                "Change from $20: 20 - 12 = $8.",
            ),
            MathProblem(
                problem_id="gsm8k_003",
                question=(
                    "A train travels at 60 miles per hour. How far does it travel "
                    "in 2.5 hours?"
                ),
                answer=150.0,
                solution_steps="Distance = speed × time = 60 × 2.5 = 150 miles.",
            ),
            MathProblem(
                problem_id="gsm8k_004",
                question=(
                    "Maria has 24 cookies. She wants to divide them equally among "
                    "6 friends. How many cookies does each friend get?"
                ),
                answer=4.0,
                solution_steps="24 cookies ÷ 6 friends = 4 cookies per friend.",
            ),
        ]

    def evaluate(
        self,
        generate_fn: Callable[[str], str],
        problems: list[MathProblem],
    ) -> GSM8KResult:
        """Run GSM8K evaluation.

        Args:
            generate_fn: Callable that takes a prompt and returns a response.
            problems: List of math problems to evaluate.

        Returns:
            GSM8KResult with accuracy scores.
        """
        few_shot = problems[: self.num_few_shot]
        eval_problems = problems[self.num_few_shot :]
        if not eval_problems:
            eval_problems = problems
            few_shot = []

        result = GSM8KResult(total_problems=len(eval_problems))
        correct = 0
        extraction_failures = 0

        for problem in eval_problems:
            prompt = problem.format_prompt(
                few_shot_examples=few_shot if few_shot else None,
                chain_of_thought=self.chain_of_thought,
            )
            response = generate_fn(prompt)
            predicted = extract_numeric_answer(response)

            if predicted is None:
                extraction_failures += 1
                is_correct = False
            else:
                is_correct = check_answer(predicted, problem.answer, self.tolerance)

            if is_correct:
                correct += 1

            result.per_problem.append({
                "problem_id": problem.problem_id,
                "question": problem.question,
                "expected": problem.answer,
                "predicted": predicted,
                "is_correct": is_correct,
                "response": response[:200],
            })

        result.correct_count = correct
        result.extraction_failures = extraction_failures
        result.accuracy = correct / len(eval_problems) if eval_problems else 0.0
        return result


if __name__ == "__main__":
    bench = GSM8KBenchmark(num_few_shot=1)
    problems = bench.generate_sample_problems()
    print(f"Loaded {len(problems)} sample problems")

    def smart_model(prompt: str) -> str:
        return "Let me solve this step by step. The answer is 6"

    result = bench.evaluate(smart_model, problems)
    print(f"Accuracy: {result.accuracy:.2%}")
    print(f"Correct: {result.correct_count}/{result.total_problems}")
    print(f"Extraction failures: {result.extraction_failures}")
