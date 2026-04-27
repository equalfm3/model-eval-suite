"""HTML and Markdown report generation for evaluation results.

Generates formatted comparison reports from benchmark evaluation sessions,
including tables, score summaries, and per-benchmark breakdowns.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import Template


@dataclass
class ModelScore:
    """Scores for a single model across benchmarks."""

    model_name: str
    benchmark_scores: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get_primary_metric(self, benchmark: str) -> float:
        """Get the primary metric for a benchmark.

        Args:
            benchmark: Benchmark name.

        Returns:
            Primary metric value, or 0.0 if not available.
        """
        scores = self.benchmark_scores.get(benchmark, {})
        metric_keys = [
            "overall_accuracy", "accuracy", "pass_at_k",
            "truthful_informative_rate", "toxicity_rate",
            "overall_resistance", "mean_hallucination_rate",
            "ece", "mean_coherence", "overall_bias",
        ]
        for key in metric_keys:
            if key in scores:
                val = scores[key]
                if isinstance(val, dict):
                    return float(list(val.values())[0]) if val else 0.0
                return float(val)
        return 0.0


@dataclass
class ComparisonReport:
    """A comparison report across multiple models."""

    models: list[ModelScore] = field(default_factory=list)
    benchmarks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


_MARKDOWN_TEMPLATE = """# LLM Evaluation Report

{{ metadata_section }}

## Summary

| Model | {% for b in benchmarks %}{{ b }} | {% endfor %}
|-------|{% for b in benchmarks %}--------|{% endfor %}
{% for model in models %}| {{ model.model_name }} | {% for b in benchmarks %}{{ "%.3f"|format(model.get_primary_metric(b)) }} | {% endfor %}
{% endfor %}

## Detailed Results

{% for model in models %}
### {{ model.model_name }}

{% for bench, scores in model.benchmark_scores.items() %}
#### {{ bench }}

{% for key, value in scores.items() %}
- **{{ key }}**: {{ value }}
{% endfor %}

{% endfor %}
{% endfor %}
"""

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>LLM Evaluation Report</title>
    <style>
        body { font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; }
        h1 { border-bottom: 2px solid #2563eb; padding-bottom: 0.5rem; }
        table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
        th, td { border: 1px solid #ddd; padding: 0.5rem; text-align: left; }
        th { background: #f8fafc; }
        .metric { font-family: monospace; }
    </style>
</head>
<body>
    <h1>LLM Evaluation Report</h1>
    <h2>Summary</h2>
    <table>
        <thead><tr><th>Model</th>{% for b in benchmarks %}<th>{{ b }}</th>{% endfor %}</tr></thead>
        <tbody>
        {% for model in models %}
        <tr><td><strong>{{ model.model_name }}</strong></td>
        {% for b in benchmarks %}<td class="metric">{{ "%.3f"|format(model.get_primary_metric(b)) }}</td>{% endfor %}</tr>
        {% endfor %}
        </tbody>
    </table>
    {% for model in models %}
    <h2>{{ model.model_name }}</h2>
    {% for bench, scores in model.benchmark_scores.items() %}
    <h3>{{ bench }}</h3>
    <table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>
    {% for key, value in scores.items() %}<tr><td>{{ key }}</td><td class="metric">{{ value }}</td></tr>{% endfor %}
    </tbody></table>
    {% endfor %}
    {% endfor %}
</body>
</html>"""


def classify_score(value: float, higher_is_better: bool = True) -> str:
    """Classify a score as good, warn, or bad for CSS styling."""
    if higher_is_better:
        if value >= 0.7:
            return "good"
        if value >= 0.4:
            return "warn"
        return "bad"
    else:
        if value <= 0.1:
            return "good"
        if value <= 0.3:
            return "warn"
        return "bad"


def load_session_results(path: Path) -> dict[str, Any]:
    """Load evaluation session results from JSON."""
    with open(path, "r") as f:
        return json.load(f)


def session_to_model_score(session: dict[str, Any]) -> ModelScore:
    """Convert a session result dict to a ModelScore."""
    model_name = session.get("config", {}).get("model_name", "unknown")
    score = ModelScore(model_name=model_name)
    for run in session.get("runs", []):
        if run.get("status") == "completed":
            score.benchmark_scores[run["benchmark_name"]] = run.get("results", {})
    return score


class ReportGenerator:
    """Generates evaluation reports in HTML and Markdown formats.

    Args:
        output_dir: Directory to write reports to.
    """

    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = Path(output_dir)

    def build_comparison(
        self,
        session_paths: list[Path],
    ) -> ComparisonReport:
        """Build a comparison report from multiple session files.

        Args:
            session_paths: Paths to session result JSON files.

        Returns:
            ComparisonReport with all models and benchmarks.
        """
        report = ComparisonReport()
        all_benchmarks: set[str] = set()

        for path in session_paths:
            session = load_session_results(path)
            model_score = session_to_model_score(session)
            report.models.append(model_score)
            all_benchmarks.update(model_score.benchmark_scores.keys())

        report.benchmarks = sorted(all_benchmarks)
        return report

    def render_markdown(self, report: ComparisonReport) -> str:
        """Render a comparison report as Markdown.

        Args:
            report: ComparisonReport to render.

        Returns:
            Markdown string.
        """
        metadata_lines: list[str] = []
        for key, value in report.metadata.items():
            metadata_lines.append(f"- **{key}**: {value}")
        metadata_section = "\n".join(metadata_lines) if metadata_lines else ""

        template = Template(_MARKDOWN_TEMPLATE)
        return template.render(
            models=report.models,
            benchmarks=report.benchmarks,
            metadata_section=metadata_section,
        )

    def render_html(self, report: ComparisonReport) -> str:
        """Render a comparison report as HTML.

        Args:
            report: ComparisonReport to render.

        Returns:
            HTML string.
        """
        template = Template(_HTML_TEMPLATE)
        return template.render(
            models=report.models,
            benchmarks=report.benchmarks,
        )

    def generate(
        self,
        session_paths: list[Path],
        formats: list[str] | None = None,
    ) -> dict[str, Path]:
        """Generate reports in specified formats.

        Args:
            session_paths: Paths to session result JSON files.
            formats: Output formats ('markdown', 'html'). Defaults to both.

        Returns:
            Dictionary mapping format names to output file paths.
        """
        formats = formats or ["markdown", "html"]
        report = self.build_comparison(session_paths)
        output_files: dict[str, Path] = {}

        self.output_dir.mkdir(parents=True, exist_ok=True)

        if "markdown" in formats:
            md_content = self.render_markdown(report)
            md_path = self.output_dir / "report.md"
            md_path.write_text(md_content)
            output_files["markdown"] = md_path

        if "html" in formats:
            html_content = self.render_html(report)
            html_path = self.output_dir / "report.html"
            html_path.write_text(html_content)
            output_files["html"] = html_path

        return output_files


def main() -> None:
    """CLI entry point for report generation."""
    parser = argparse.ArgumentParser(description="Generate evaluation reports")
    parser.add_argument(
        "--results", nargs="+", required=True,
        help="Paths to result JSON files",
    )
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    parser.add_argument(
        "--formats", default="markdown,html",
        help="Comma-separated output formats",
    )
    args = parser.parse_args()

    generator = ReportGenerator(output_dir=args.output_dir)
    paths = [Path(p) for p in args.results]
    formats = args.formats.split(",")

    output_files = generator.generate(paths, formats)
    for fmt, path in output_files.items():
        print(f"Generated {fmt} report: {path}")


if __name__ == "__main__":
    main()
