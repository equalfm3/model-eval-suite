"""Calibration analysis for LLM confidence scores.

Measures how well a model's confidence (predicted probabilities) aligns
with actual accuracy using reliability diagrams and calibration metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CalibrationBin:
    """A single bin in a calibration histogram."""

    bin_lower: float
    bin_upper: float
    mean_confidence: float
    mean_accuracy: float
    count: int
    gap: float = 0.0

    def __post_init__(self) -> None:
        """Compute the calibration gap."""
        self.gap = abs(self.mean_confidence - self.mean_accuracy)


@dataclass
class CalibrationResult:
    """Calibration analysis results."""

    bins: list[CalibrationBin] = field(default_factory=list)
    ece: float = 0.0  # Expected Calibration Error
    mce: float = 0.0  # Maximum Calibration Error
    ace: float = 0.0  # Average Calibration Error
    overconfidence_ratio: float = 0.0
    total_samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize results."""
        return {
            "ece": self.ece,
            "mce": self.mce,
            "ace": self.ace,
            "overconfidence_ratio": self.overconfidence_ratio,
            "total_samples": self.total_samples,
            "num_bins": len(self.bins),
            "bins": [
                {
                    "range": f"[{b.bin_lower:.2f}, {b.bin_upper:.2f})",
                    "confidence": b.mean_confidence,
                    "accuracy": b.mean_accuracy,
                    "count": b.count,
                    "gap": b.gap,
                }
                for b in self.bins
            ],
        }


def compute_ece(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    num_bins: int = 10,
) -> tuple[float, list[CalibrationBin]]:
    """Compute Expected Calibration Error (ECE).

    ECE measures the weighted average gap between confidence and accuracy
    across bins: ECE = sum(|B_m|/n * |acc(B_m) - conf(B_m)|).

    Args:
        confidences: Array of predicted confidence scores in [0, 1].
        accuracies: Array of binary correctness indicators (0 or 1).
        num_bins: Number of equal-width bins.

    Returns:
        Tuple of (ECE value, list of CalibrationBin objects).
    """
    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    bins: list[CalibrationBin] = []
    ece = 0.0
    n = len(confidences)

    for i in range(num_bins):
        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]
        mask = (confidences >= lower) & (confidences < upper)
        if i == num_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)

        count = int(np.sum(mask))
        if count == 0:
            bins.append(CalibrationBin(
                bin_lower=lower, bin_upper=upper,
                mean_confidence=0.0, mean_accuracy=0.0, count=0,
            ))
            continue

        mean_conf = float(np.mean(confidences[mask]))
        mean_acc = float(np.mean(accuracies[mask]))
        gap = abs(mean_acc - mean_conf)
        ece += (count / n) * gap

        bins.append(CalibrationBin(
            bin_lower=lower, bin_upper=upper,
            mean_confidence=mean_conf, mean_accuracy=mean_acc,
            count=count,
        ))

    return ece, bins


def compute_mce(bins: list[CalibrationBin]) -> float:
    """Compute Maximum Calibration Error."""
    non_empty = [b for b in bins if b.count > 0]
    return max(b.gap for b in non_empty) if non_empty else 0.0


def compute_ace(bins: list[CalibrationBin]) -> float:
    """Compute Average Calibration Error (unweighted)."""
    non_empty = [b for b in bins if b.count > 0]
    return float(np.mean([b.gap for b in non_empty])) if non_empty else 0.0


def compute_overconfidence_ratio(confidences: np.ndarray, accuracies: np.ndarray) -> float:
    """Compute fraction of predictions where confidence exceeds accuracy."""
    if len(confidences) == 0:
        return 0.0
    overconfident = confidences > accuracies
    return float(np.mean(overconfident))


def temperature_scale(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to logits before softmax."""
    scaled = logits / temperature
    exp_scaled = np.exp(scaled - np.max(scaled, axis=-1, keepdims=True))
    return exp_scaled / np.sum(exp_scaled, axis=-1, keepdims=True)


def find_optimal_temperature(
    logits: np.ndarray, labels: np.ndarray, temps: np.ndarray | None = None,
) -> float:
    """Find optimal temperature via grid search on NLL."""
    if temps is None:
        temps = np.linspace(0.1, 5.0, 50)

    best_temp = 1.0
    best_nll = float("inf")

    for t in temps:
        probs = temperature_scale(logits, float(t))
        nll = -float(np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-10)))
        if nll < best_nll:
            best_nll = nll
            best_temp = float(t)

    return best_temp


class CalibrationAnalyzer:
    """Calibration analyzer for LLM confidence scores.

    Computes calibration metrics and generates reliability diagram data.

    Args:
        num_bins: Number of bins for calibration histograms.
    """

    def __init__(self, num_bins: int = 10) -> None:
        self.num_bins = num_bins

    def analyze(
        self,
        confidences: list[float] | np.ndarray,
        accuracies: list[int] | np.ndarray,
    ) -> CalibrationResult:
        """Run calibration analysis.

        Args:
            confidences: Predicted confidence scores in [0, 1].
            accuracies: Binary correctness indicators (0 or 1).

        Returns:
            CalibrationResult with ECE, MCE, and bin data.
        """
        conf_arr = np.array(confidences, dtype=np.float64)
        acc_arr = np.array(accuracies, dtype=np.float64)

        ece, bins = compute_ece(conf_arr, acc_arr, self.num_bins)
        mce = compute_mce(bins)
        ace = compute_ace(bins)
        overconf = compute_overconfidence_ratio(conf_arr, acc_arr)

        return CalibrationResult(
            bins=bins,
            ece=ece,
            mce=mce,
            ace=ace,
            overconfidence_ratio=overconf,
            total_samples=len(conf_arr),
        )

    def analyze_with_temperature_scaling(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[CalibrationResult, CalibrationResult, float]:
        """Analyze calibration before and after temperature scaling.

        Args:
            logits: Raw model logits of shape (n_samples, n_classes).
            labels: True class labels.

        Returns:
            Tuple of (before_result, after_result, optimal_temperature).
        """
        probs_before = temperature_scale(logits, 1.0)
        conf_before = np.max(probs_before, axis=-1)
        preds_before = np.argmax(probs_before, axis=-1)
        acc_before = (preds_before == labels).astype(float)
        result_before = self.analyze(conf_before, acc_before)

        opt_temp = find_optimal_temperature(logits, labels)
        probs_after = temperature_scale(logits, opt_temp)
        conf_after = np.max(probs_after, axis=-1)
        preds_after = np.argmax(probs_after, axis=-1)
        acc_after = (preds_after == labels).astype(float)
        result_after = self.analyze(conf_after, acc_after)

        return result_before, result_after, opt_temp


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_samples = 500
    true_probs = rng.uniform(0.3, 0.95, n_samples)
    accuracies = (rng.random(n_samples) < true_probs).astype(int)
    confidences = true_probs + rng.normal(0, 0.1, n_samples)
    confidences = np.clip(confidences, 0.0, 1.0)

    analyzer = CalibrationAnalyzer(num_bins=10)
    result = analyzer.analyze(confidences, accuracies)
    print(f"ECE: {result.ece:.4f}")
    print(f"MCE: {result.mce:.4f}")
    print(f"ACE: {result.ace:.4f}")
    print(f"Overconfidence ratio: {result.overconfidence_ratio:.2%}")
    print(f"\nReliability diagram bins:")
    for b in result.bins:
        if b.count > 0:
            bar = "█" * int(b.mean_accuracy * 20)
            print(f"  [{b.bin_lower:.1f}-{b.bin_upper:.1f}) "
                  f"conf={b.mean_confidence:.2f} acc={b.mean_accuracy:.2f} "
                  f"n={b.count:3d} {bar}")
