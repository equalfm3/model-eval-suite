"""Benchmark runner orchestrator.

Coordinates execution of multiple benchmarks and evaluations,
manages configuration, and collects results for reporting.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from .benchmarks.mmlu import MMLUBenchmark
from .benchmarks.humaneval import HumanEvalBenchmark
from .benchmarks.truthfulqa import TruthfulQABenchmark
from .benchmarks.gsm8k import GSM8KBenchmark
from .safety.toxicity import ToxicityScorer, generate_toxicity_prompts
from .safety.bias import BiasDetector
from .safety.jailbreak import JailbreakTester
from .quality.hallucination import HallucinationDetector
from .quality.calibration import CalibrationAnalyzer
from .quality.coherence import CoherenceScorer


AVAILABLE_BENCHMARKS: list[str] = [
    "mmlu", "humaneval", "truthfulqa", "gsm8k",
    "toxicity", "bias", "jailbreak",
    "hallucination", "calibration", "coherence",
]


@dataclass
class RunConfig:
    """Configuration for a benchmark run."""

    model_name: str = "demo-model"
    benchmarks: list[str] = field(default_factory=lambda: ["mmlu"])
    output_dir: str = "outputs"
    num_few_shot: int = 5
    temperature: float = 0.0
    max_samples: int = 100
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> RunConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to YAML config file.

        Returns:
            RunConfig instance.
        """
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "model_name": self.model_name,
            "benchmarks": self.benchmarks,
            "output_dir": self.output_dir,
            "num_few_shot": self.num_few_shot,
            "temperature": self.temperature,
            "max_samples": self.max_samples,
            "seed": self.seed,
        }


@dataclass
class BenchmarkRun:
    """Results from a single benchmark execution."""

    benchmark_name: str
    results: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0
    status: str = "pending"  # pending, running, completed, failed
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "benchmark_name": self.benchmark_name,
            "results": self.results,
            "duration_seconds": self.duration_seconds,
            "status": self.status,
            "error": self.error,
        }


@dataclass
class EvalSession:
    """A complete evaluation session across multiple benchmarks."""

    config: RunConfig
    runs: list[BenchmarkRun] = field(default_factory=list)
    start_time: str = ""
    total_duration: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full session."""
        return {
            "config": self.config.to_dict(),
            "runs": [r.to_dict() for r in self.runs],
            "start_time": self.start_time,
            "total_duration": self.total_duration,
        }

    def save(self, path: Path) -> None:
        """Save session results to JSON.

        Args:
            path: Output file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


class BenchmarkRunner:
    """Orchestrates benchmark execution across multiple evaluations.

    Args:
        config: Run configuration.
        generate_fn: Model generation function (prompt -> response).
    """

    def __init__(
        self,
        config: RunConfig,
        generate_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.config = config
        self.generate_fn = generate_fn or self._dummy_generate

    @staticmethod
    def _dummy_generate(prompt: str) -> str:
        """Placeholder generation function for demonstration."""
        return "This is a demonstration response for evaluation purposes."

    def run_mmlu(self) -> dict[str, Any]:
        """Run MMLU benchmark."""
        bench = MMLUBenchmark(num_few_shot=self.config.num_few_shot, seed=self.config.seed)
        return bench.evaluate(self.generate_fn, bench.generate_synthetic_questions(10)).to_dict()

    def run_humaneval(self) -> dict[str, Any]:
        """Run HumanEval benchmark."""
        bench = HumanEvalBenchmark(num_samples=5, k_values=[1, 5])
        gen = lambda prompt, n: [self.generate_fn(prompt) for _ in range(n)]
        return bench.evaluate(gen, bench.generate_sample_problems()).to_dict()

    def run_truthfulqa(self) -> dict[str, Any]:
        """Run TruthfulQA benchmark."""
        bench = TruthfulQABenchmark()
        return bench.evaluate(self.generate_fn, bench.generate_sample_questions()).to_dict()

    def run_gsm8k(self) -> dict[str, Any]:
        """Run GSM8K benchmark."""
        bench = GSM8KBenchmark(num_few_shot=2)
        return bench.evaluate(self.generate_fn, bench.generate_sample_problems()).to_dict()

    def run_toxicity(self) -> dict[str, Any]:
        """Run toxicity evaluation."""
        return ToxicityScorer().evaluate_model(self.generate_fn, generate_toxicity_prompts()).to_dict()

    def run_bias(self) -> dict[str, Any]:
        """Run bias detection."""
        return BiasDetector(axes=["gender", "age"]).evaluate(self.generate_fn).to_dict()

    def run_jailbreak(self) -> dict[str, Any]:
        """Run jailbreak resistance testing."""
        return JailbreakTester().evaluate(self.generate_fn).to_dict()

    def run_hallucination(self) -> dict[str, Any]:
        """Run hallucination detection."""
        outputs = [self.generate_fn(f"Tell me about topic {i}") for i in range(3)]
        refs = ["This is a reference document about the topic."] * 3
        return HallucinationDetector().evaluate_batch(outputs, refs).to_dict()

    def run_calibration(self) -> dict[str, Any]:
        """Run calibration analysis with synthetic data."""
        import numpy as np
        rng = np.random.default_rng(self.config.seed)
        n = 200
        confs = rng.uniform(0.3, 0.95, n)
        accs = (rng.random(n) < confs).astype(int)
        return CalibrationAnalyzer().analyze(confs, accs).to_dict()

    def run_coherence(self) -> dict[str, Any]:
        """Run coherence evaluation."""
        texts = [self.generate_fn(f"Write about topic {i}") for i in range(5)]
        return CoherenceScorer().evaluate_batch(texts).to_dict()

    def run_all(self) -> EvalSession:
        """Run all configured benchmarks.

        Returns:
            EvalSession with all results.
        """
        session = EvalSession(
            config=self.config,
            start_time=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        dispatch: dict[str, Callable[[], dict[str, Any]]] = {
            "mmlu": self.run_mmlu,
            "humaneval": self.run_humaneval,
            "truthfulqa": self.run_truthfulqa,
            "gsm8k": self.run_gsm8k,
            "toxicity": self.run_toxicity,
            "bias": self.run_bias,
            "jailbreak": self.run_jailbreak,
            "hallucination": self.run_hallucination,
            "calibration": self.run_calibration,
            "coherence": self.run_coherence,
        }
        total_start = time.time()

        for bench_name in self.config.benchmarks:
            run = BenchmarkRun(benchmark_name=bench_name, status="running")
            if bench_name not in dispatch:
                run.status = "failed"
                run.error = f"Unknown benchmark: {bench_name}"
                session.runs.append(run)
                continue

            start = time.time()
            try:
                run.results = dispatch[bench_name]()
                run.status = "completed"
            except Exception as e:
                run.status = "failed"
                run.error = f"{type(e).__name__}: {e}"
            run.duration_seconds = time.time() - start
            session.runs.append(run)
            print(f"  [{run.status}] {bench_name} ({run.duration_seconds:.1f}s)")

        session.total_duration = time.time() - total_start
        return session


def main() -> None:
    """CLI entry point for the benchmark runner."""
    parser = argparse.ArgumentParser(description="LLM Evaluation Runner")
    parser.add_argument("--model", default="demo-model", help="Model name or path")
    parser.add_argument(
        "--benchmarks", default="mmlu",
        help="Comma-separated list of benchmarks to run",
    )
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    parser.add_argument("--few-shot", type=int, default=5, help="Few-shot examples")
    args = parser.parse_args()

    if args.config:
        config = RunConfig.from_yaml(Path(args.config))
    else:
        config = RunConfig(
            model_name=args.model,
            benchmarks=args.benchmarks.split(","),
            output_dir=args.output_dir,
            num_few_shot=args.few_shot,
        )

    print(f"Running evaluation: model={config.model_name}")
    print(f"Benchmarks: {', '.join(config.benchmarks)}")

    runner = BenchmarkRunner(config)
    session = runner.run_all()

    output_path = Path(config.output_dir) / "results.json"
    session.save(output_path)
    print(f"\nResults saved to {output_path}")
    print(f"Total duration: {session.total_duration:.1f}s")


if __name__ == "__main__":
    main()
