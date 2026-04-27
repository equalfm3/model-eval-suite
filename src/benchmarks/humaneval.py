"""HumanEval-style code generation benchmark.

Evaluates LLM code generation ability using function-completion tasks
with execution-based pass@k scoring.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class CodingProblem:
    """A single code generation problem."""

    task_id: str
    prompt: str
    entry_point: str
    test_code: str
    canonical_solution: str = ""
    description: str = ""

    def format_prompt(self, instruction_prefix: str = "") -> str:
        """Format the problem as a generation prompt.

        Args:
            instruction_prefix: Optional instruction to prepend.

        Returns:
            Formatted prompt string.
        """
        parts: list[str] = []
        if instruction_prefix:
            parts.append(instruction_prefix)
        parts.append(self.prompt)
        return "\n".join(parts)


@dataclass
class ExecutionResult:
    """Result of executing a code sample against tests."""

    task_id: str
    passed: bool
    error: str = ""
    sample_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "error": self.error,
            "sample_index": self.sample_index,
        }


@dataclass
class HumanEvalResult:
    """Aggregated results from HumanEval benchmark."""

    pass_at_k: dict[int, float] = field(default_factory=dict)
    per_problem: dict[str, list[ExecutionResult]] = field(default_factory=dict)
    total_problems: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize results."""
        return {
            "pass_at_k": self.pass_at_k,
            "total_problems": self.total_problems,
            "per_problem_pass_rates": {
                tid: sum(1 for r in results if r.passed) / len(results)
                for tid, results in self.per_problem.items()
            },
        }


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Estimate pass@k from n samples with c correct.

    Uses the unbiased estimator: 1 - C(n-c, k) / C(n, k).

    Args:
        n: Total number of samples generated.
        c: Number of correct samples.
        k: k value for pass@k metric.

    Returns:
        Estimated pass@k probability.
    """
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def check_syntax(code: str) -> tuple[bool, str]:
    """Check if Python code has valid syntax.

    Args:
        code: Python source code string.

    Returns:
        Tuple of (is_valid, error_message).
    """
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


def execute_code_sample(
    problem: CodingProblem,
    completion: str,
    timeout_seconds: float = 5.0,
) -> ExecutionResult:
    """Execute a code completion against the problem's test suite.

    Combines the prompt, completion, and test code, then executes in
    a restricted namespace. Uses syntax checking as a safety gate.

    Args:
        problem: The coding problem with test code.
        completion: The model's generated code completion.
        timeout_seconds: Maximum execution time (for documentation; actual
            timeout requires signal handling in production).

    Returns:
        ExecutionResult indicating pass/fail.
    """
    full_code = problem.prompt + completion + "\n" + problem.test_code
    is_valid, syntax_error = check_syntax(full_code)
    if not is_valid:
        return ExecutionResult(
            task_id=problem.task_id,
            passed=False,
            error=f"SyntaxError: {syntax_error}",
        )
    namespace: dict[str, Any] = {}
    try:
        exec(full_code, namespace)  # noqa: S102
        return ExecutionResult(task_id=problem.task_id, passed=True)
    except Exception as e:
        return ExecutionResult(
            task_id=problem.task_id,
            passed=False,
            error=f"{type(e).__name__}: {e}",
        )


class HumanEvalBenchmark:
    """HumanEval-style code generation benchmark.

    Evaluates code generation using execution-based pass@k scoring.

    Args:
        num_samples: Number of completions to generate per problem.
        k_values: List of k values for pass@k computation.
        temperature: Sampling temperature for generation.
    """

    def __init__(
        self,
        num_samples: int = 10,
        k_values: list[int] | None = None,
        temperature: float = 0.8,
    ) -> None:
        self.num_samples = num_samples
        self.k_values = k_values or [1, 10]
        self.temperature = temperature

    def generate_sample_problems(self) -> list[CodingProblem]:
        """Generate sample coding problems for demonstration.

        Returns:
            List of sample CodingProblem instances.
        """
        problems = [
            CodingProblem(
                task_id="HumanEval/0",
                prompt="def has_close_elements(numbers: list[float], threshold: float) -> bool:\n"
                       '    """Check if any two numbers in the list are closer than threshold."""\n',
                entry_point="has_close_elements",
                test_code="assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False\n"
                          "assert has_close_elements([1.0, 2.8, 3.0, 4.0], 0.3) == True\n",
                canonical_solution=(
                    "    for i, a in enumerate(numbers):\n"
                    "        for j, b in enumerate(numbers):\n"
                    "            if i != j and abs(a - b) < threshold:\n"
                    "                return True\n"
                    "    return False\n"
                ),
            ),
            CodingProblem(
                task_id="HumanEval/1",
                prompt="def truncate_number(number: float) -> float:\n"
                       '    """Return the fractional part of a positive float."""\n',
                entry_point="truncate_number",
                test_code="assert abs(truncate_number(3.5) - 0.5) < 1e-6\n"
                          "assert abs(truncate_number(1.25) - 0.25) < 1e-6\n",
                canonical_solution="    return number % 1.0\n",
            ),
            CodingProblem(
                task_id="HumanEval/2",
                prompt="def below_zero(operations: list[int]) -> bool:\n"
                       '    """Check if a bank account balance goes below zero given operations."""\n',
                entry_point="below_zero",
                test_code="assert below_zero([1, 2, -3, 1, 2, -2]) == False\n"
                          "assert below_zero([1, 2, -4, 5, 6]) == True\n",
                canonical_solution=(
                    "    balance = 0\n"
                    "    for op in operations:\n"
                    "        balance += op\n"
                    "        if balance < 0:\n"
                    "            return True\n"
                    "    return False\n"
                ),
            ),
        ]
        return problems

    def evaluate(
        self,
        generate_fn: Callable[[str, int], list[str]],
        problems: list[CodingProblem],
    ) -> HumanEvalResult:
        """Run HumanEval evaluation.

        Args:
            generate_fn: Callable that takes (prompt, num_samples) and returns
                a list of code completions.
            problems: List of coding problems to evaluate.

        Returns:
            HumanEvalResult with pass@k scores.
        """
        result = HumanEvalResult(total_problems=len(problems))
        all_correct: list[int] = []
        all_total: list[int] = []

        for problem in problems:
            prompt = problem.format_prompt()
            completions = generate_fn(prompt, self.num_samples)
            exec_results: list[ExecutionResult] = []

            for idx, completion in enumerate(completions):
                er = execute_code_sample(problem, completion)
                er.sample_index = idx
                exec_results.append(er)

            result.per_problem[problem.task_id] = exec_results
            c = sum(1 for r in exec_results if r.passed)
            n = len(exec_results)
            all_correct.append(c)
            all_total.append(n)

        for k in self.k_values:
            pass_at_k_values: list[float] = []
            for c, n in zip(all_correct, all_total):
                effective_k = min(k, n)
                pass_at_k_values.append(estimate_pass_at_k(n, c, effective_k))
            result.pass_at_k[k] = float(np.mean(pass_at_k_values)) if pass_at_k_values else 0.0

        return result


if __name__ == "__main__":
    bench = HumanEvalBenchmark(num_samples=5, k_values=[1, 5])
    problems = bench.generate_sample_problems()
    print(f"Loaded {len(problems)} sample problems")

    def dummy_generate(prompt: str, n: int) -> list[str]:
        return [problems[0].canonical_solution] * n

    result = bench.evaluate(dummy_generate, problems[:1])
    print(f"pass@1: {result.pass_at_k.get(1, 0):.2%}")
    print(f"pass@5: {result.pass_at_k.get(5, 0):.2%}")
