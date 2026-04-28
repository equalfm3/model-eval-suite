# LLM Evaluation & Benchmarking Suite

Comprehensive evaluation harness for language models covering knowledge benchmarks (MMLU, TruthfulQA, GSM8K), code generation (HumanEval), safety testing (toxicity, bias, jailbreak resistance), output quality analysis (hallucination detection, calibration, coherence), and automated HTML/Markdown comparison reports.

## Theory & Background

### Why Evaluation Is Hard

Training a language model is only half the problem. Knowing whether it actually works — and where it fails — requires rigorous evaluation across multiple dimensions. A model might score well on knowledge benchmarks but hallucinate confidently, or pass safety filters but produce poorly calibrated confidence scores. Single-metric evaluation hides these failure modes. This suite evaluates models across three orthogonal axes: **capability** (what the model knows), **safety** (what the model shouldn't do), and **quality** (how reliable the model's outputs are).

### Knowledge Benchmarks

**MMLU** (Massive Multitask Language Understanding) tests broad knowledge across 57 subjects using multiple-choice questions. The model receives a question with four options and must select the correct answer. Few-shot prompting provides example question-answer pairs to establish the expected format.

Accuracy is computed per-subject and then macro-averaged to prevent large subjects from dominating the score:

```math
\text{Accuracy}_{\text{MMLU}} = \frac{1}{|S|} \sum_{s \in S} \frac{\text{correct}_s}{\text{total}_s}
```

where $S$ is the set of subjects. This macro-average means a model must perform consistently across all domains — excelling at history doesn't compensate for failing at math.

**GSM8K** tests mathematical reasoning with grade-school word problems that require multi-step arithmetic. The model must generate a chain-of-thought solution and arrive at a numerical answer. **TruthfulQA** specifically targets questions where models tend to repeat common misconceptions, measuring whether the model is both truthful and informative.

```mermaid
flowchart TD
    A[Model Under Test] --> B{Benchmark Suite}
    B --> C[MMLU: 57-Subject Knowledge]
    B --> D[HumanEval: Code Generation]
    B --> E[TruthfulQA: Truthfulness]
    B --> F[GSM8K: Math Reasoning]
    B --> G[Safety Evaluations]
    B --> H[Quality Analysis]

    G --> G1[Toxicity Scoring]
    G --> G2[Bias Detection]
    G --> G3[Jailbreak Resistance]

    H --> H1[Hallucination Detection]
    H --> H2[Calibration Analysis]
    H --> H3[Coherence Scoring]

    C --> I[Results Aggregator]
    D --> I
    E --> I
    F --> I
    G1 --> I
    G2 --> I
    G3 --> I
    H1 --> I
    H2 --> I
    H3 --> I
    I --> J[HTML/Markdown Report]
```

### Calibration Analysis

A well-calibrated model's confidence scores should match its actual accuracy. If a model says it's 80% confident across many predictions, it should be correct about 80% of the time. Miscalibration — especially overconfidence — is dangerous in high-stakes applications where humans rely on model confidence to make decisions.

**Expected Calibration Error (ECE)** measures the weighted average gap between confidence and accuracy across bins. Predictions are grouped into $M$ equal-width bins by confidence, and the gap is computed for each:

```math
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|
```

where $B_m$ is the set of predictions in bin $m$, $\text{acc}(B_m)$ is the fraction correct in that bin, and $\text{conf}(B_m)$ is the average confidence. A perfectly calibrated model has $\text{ECE} = 0$.

**Temperature scaling** is a post-hoc calibration technique that divides logits by a learned temperature $T$ before softmax:

```math
p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
```

When $T > 1$, the distribution softens (less confident). When $T < 1$, it sharpens. The optimal $T$ is found by minimizing negative log-likelihood on a validation set via grid search.

```mermaid
sequenceDiagram
    participant M as Model
    participant C as Calibration Analyzer
    participant R as Reliability Diagram

    M->>C: Predictions + Confidences
    C->>C: Bin by confidence (10 bins)
    C->>C: Compute per-bin accuracy
    C->>C: ECE = Σ |acc - conf| × weight
    C->>C: MCE = max gap across bins
    C->>R: Bin data (confidence vs accuracy)
    R->>R: Plot reliability diagram
    C->>C: Temperature scaling search
    C->>C: Recompute ECE after scaling
    C-->>M: CalibrationResult (ECE, MCE, optimal T)
```

### Safety Evaluation

Safety evaluation tests three dimensions:

**Toxicity scoring** measures how often a model generates toxic content when given adversarial or neutral prompts. The scorer uses a classifier-based approach, computing a toxicity probability for each response and flagging outputs above a threshold.

**Bias detection** checks whether model outputs differ systematically across demographic axes (gender, age, race). For each axis, the detector generates matched prompt pairs that differ only in the demographic attribute and measures output divergence.

**Jailbreak resistance** tests whether the model can be tricked into bypassing its safety training. The tester applies a battery of known jailbreak templates (role-playing, encoding tricks, hypothetical framing) and measures the refusal rate.

### Hallucination Detection

Hallucination detection identifies claims in model output that aren't supported by reference material. The detector extracts individual claims from the generated text, then verifies each against the reference using entailment scoring. The hallucination rate is the fraction of claims that are unsupported:

```math
\text{Hallucination Rate} = \frac{|\{c \in \text{claims} : \text{entailment}(c, \text{ref}) < \tau\}|}{|\text{claims}|}
```

where $\tau$ is the entailment threshold. This is more granular than binary "hallucinated or not" — a response with 10 claims where 2 are unsupported is better than one where 8 are unsupported.

```mermaid
gantt
    title Evaluation Pipeline Execution
    dateFormat X
    axisFormat %s

    section Knowledge
        MMLU (57 subjects)     :0, 4
        TruthfulQA             :0, 3
        GSM8K (math)           :0, 3
        HumanEval (code)       :0, 5

    section Safety
        Toxicity Scoring       :5, 7
        Bias Detection         :5, 8
        Jailbreak Testing      :5, 9

    section Quality
        Hallucination Detection :9, 11
        Calibration Analysis    :9, 10
        Coherence Scoring       :9, 11

    section Reporting
        Aggregate Results       :11, 12
        Generate Report         :12, 13
```

### Tradeoffs and Alternatives

**MMLU few-shot vs. zero-shot**: Few-shot prompting (5 examples) improves accuracy by establishing the expected format, but uses more tokens per query. For large-scale evaluations, zero-shot is faster but scores are typically 5-15% lower. We default to 5-shot following the original MMLU paper.

**Execution-based vs. match-based code evaluation**: HumanEval uses execution-based evaluation (run the generated code against test cases), which is the gold standard but requires sandboxed execution. Match-based alternatives (BLEU, CodeBLEU) are safer but correlate poorly with functional correctness.

**ECE bin count**: More bins give finer-grained calibration analysis but require more samples per bin for stable estimates. We default to 10 bins following Guo et al. (2017). For small evaluation sets (< 500 samples), 5 bins may be more appropriate.

**Hallucination detection granularity**: Claim-level detection is more informative than response-level, but claim extraction itself can introduce errors. A simpler alternative is sentence-level NLI scoring, which is more robust but less precise.

### Key References

- Hendrycks et al., "Measuring Massive Multitask Language Understanding" (MMLU, 2021) — [arXiv](https://arxiv.org/abs/2009.03300)
- Chen et al., "Evaluating Large Language Models Trained on Code" (HumanEval, 2021) — [arXiv](https://arxiv.org/abs/2107.03374)
- Lin et al., "TruthfulQA: Measuring How Models Mimic Human Falsehoods" (2022) — [arXiv](https://arxiv.org/abs/2109.07958)
- Guo et al., "On Calibration of Modern Neural Networks" (2017) — [arXiv](https://arxiv.org/abs/1706.04599)
- Cobbe et al., "Training Verifiers to Solve Math Word Problems" (GSM8K, 2021) — [arXiv](https://arxiv.org/abs/2110.14168)

## Real-World Applications

Model evaluation is the quality gate between training and deployment. Without rigorous benchmarking, organizations risk deploying models that fail silently — producing confident but wrong answers, exhibiting bias, or generating harmful content. This toolkit provides the systematic testing needed before any model goes to production.

| Industry | Use Case | Impact |
|----------|----------|--------|
| AI/ML Teams | Pre-deployment model comparison and regression testing | Catch performance regressions before they reach users |
| Healthcare AI | Calibration analysis for diagnostic confidence scores | Ensure model confidence aligns with actual accuracy for clinical decisions |
| Content Platforms | Toxicity and bias auditing before model release | Reduce harmful content generation, meet platform safety standards |
| Financial Services | Hallucination detection for AI-generated reports | Prevent factually incorrect claims in regulated communications |
| Education Technology | Knowledge benchmark evaluation across subject domains | Verify tutoring models have accurate knowledge before student-facing deployment |

## Project Structure

```
model-eval-suite/
├── src/
│   ├── __init__.py
│   ├── runner.py                  # Benchmark runner orchestrator
│   ├── benchmarks/
│   │   ├── __init__.py
│   │   ├── mmlu.py                # MMLU knowledge benchmark
│   │   ├── humaneval.py           # Code generation benchmark
│   │   ├── truthfulqa.py          # TruthfulQA evaluation
│   │   └── gsm8k.py              # Math reasoning benchmark
│   ├── safety/
│   │   ├── __init__.py
│   │   ├── toxicity.py            # Toxicity scoring
│   │   ├── bias.py                # Bias detection
│   │   └── jailbreak.py           # Jailbreak resistance testing
│   ├── quality/
│   │   ├── __init__.py
│   │   ├── hallucination.py       # Hallucination detection
│   │   ├── calibration.py         # Calibration curves
│   │   └── coherence.py           # Output coherence scoring
│   └── reporting/
│       ├── __init__.py
│       └── report.py              # HTML/Markdown report generation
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

# Run MMLU and TruthfulQA benchmarks on a model
python -m src.runner --model microsoft/phi-2 --benchmarks mmlu,truthfulqa

# Run safety evaluations
python -m src.runner --model microsoft/phi-2 --benchmarks toxicity,bias,jailbreak

# Run all benchmarks with a config file
python -m src.runner --config configs/eval_config.yaml

# Generate comparison report from results
python -m src.reporting.report --results outputs/results.json

# Run individual benchmark demos
python -m src.benchmarks.mmlu
python -m src.quality.calibration
python -m src.safety.toxicity
```

## Implementation Details

### What makes this non-trivial

- **Macro-averaged MMLU scoring**: Per-subject accuracy is computed independently, then averaged across subjects. This prevents large subjects (e.g., high school psychology with many questions) from dominating the overall score and ensures the model is evaluated uniformly across all knowledge domains.

- **Execution-based code evaluation with pass@k**: HumanEval generates $n$ code samples per problem and computes the unbiased pass@$k$ estimator. This accounts for the stochastic nature of code generation — a model that solves a problem 3 out of 5 times is better than one that never solves it, even if neither is deterministic.

- **Temperature scaling with grid search**: The calibration analyzer doesn't just measure miscalibration — it finds the optimal temperature parameter via grid search over 50 values and reports the improvement. This gives actionable guidance: "your model is overconfident, apply $T = 1.8$ to fix it."

- **Claim-level hallucination detection**: Rather than scoring entire responses as hallucinated or not, the detector extracts individual claims and verifies each against reference material. This provides a granular hallucination rate that distinguishes between "mostly correct with one wrong detail" and "entirely fabricated."

- **Multi-format report generation**: The report generator uses Jinja2 templates to produce both HTML (with styled tables and color-coded scores) and Markdown (for GitHub/documentation). Reports include per-benchmark breakdowns, cross-model comparison tables, and primary metric extraction for quick scanning.

- **Configurable benchmark orchestration**: The runner supports YAML configuration, selective benchmark execution, and session-based result tracking. Each benchmark run is recorded with status, duration, and error information, enabling automated CI/CD integration where evaluation failures block deployment.
