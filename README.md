# LLM Evaluation & Benchmarking Suite

Comprehensive evaluation harness for language models: knowledge benchmarks (MMLU), code generation (HumanEval), toxicity detection, hallucination scoring, calibration analysis, and automated comparison reports.

## What This Covers

- MMLU-style knowledge evaluation (multiple choice)
- HumanEval-style code generation with execution-based scoring
- Toxicity scoring with classifier-based detection
- Hallucination detection: claim extraction + fact verification
- Calibration analysis: confidence vs accuracy curves
- Automated comparison reports across models
- Support for local models and API-based models

## Structure

```
├── src/
│   ├── benchmarks/
│   │   ├── mmlu.py            # MMLU knowledge benchmark
│   │   ├── humaneval.py       # Code generation benchmark
│   │   ├── truthfulqa.py      # TruthfulQA evaluation
│   │   └── gsm8k.py           # Math reasoning benchmark
│   ├── safety/
│   │   ├── toxicity.py        # Toxicity scoring
│   │   ├── bias.py            # Bias detection
│   │   └── jailbreak.py       # Jailbreak resistance testing
│   ├── quality/
│   │   ├── hallucination.py   # Hallucination detection
│   │   ├── calibration.py     # Calibration curves
│   │   └── coherence.py       # Output coherence scoring
│   ├── runner.py              # Benchmark runner orchestrator
│   └── reporting/
│       └── report.py          # HTML/Markdown report generation
├── configs/
│   └── eval_config.yaml
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
# Run MMLU benchmark on a model
python -m src.runner --model microsoft/phi-2 --benchmarks mmlu,truthfulqa
# Run safety evaluations
python -m src.runner --model microsoft/phi-2 --benchmarks toxicity,jailbreak
# Generate comparison report
python -m src.reporting.report --results outputs/results.json
```
