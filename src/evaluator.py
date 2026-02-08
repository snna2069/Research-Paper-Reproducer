"""
EvaluationAgent

Computes a reproducibility score (0-100) by comparing the reproduced
metric against the metric reported in the original paper.
"""

from src.schemas import ExperimentConfig, ReproductionResult


def compute_reproducibility_score(
    config: ExperimentConfig,
    result: ReproductionResult,
) -> float:
    """
    Compute a reproducibility score from 0 to 100.

    Scoring method:
        - If training failed: 0
        - Otherwise: 100 * (1 - relative_error), clamped to [0, 100]
        - relative_error = |reported - reproduced| / max(|reported|, |reproduced|, epsilon)

    This is a simplified metric appropriate for an MVP. A production system
    would use metric-specific comparison (e.g., accuracy within CI, BLEU
    thresholds, etc.).
    """
    if not result.success:
        return 0.0

    reported = config.reported_score
    reproduced = result.reproduced_score

    # Both zero = perfect match
    if reported == 0.0 and reproduced == 0.0:
        return 100.0

    denominator = max(abs(reported), abs(reproduced), 1e-8)
    relative_error = abs(reported - reproduced) / denominator

    score = (1.0 - relative_error) * 100.0
    score = max(0.0, min(100.0, score))

    return round(score, 2)
