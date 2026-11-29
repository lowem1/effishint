"""Pure scoring functions over a claims x heuristics 0/1 matrix. No LLM calls here.

Definitions (w = heuristic weights normalised so positive heuristics have mean 1):

Recall (weighted coverage)
    R = sum_j w_j * covered_j / sum_j w_j     over positive heuristics j,
    covered_j = 1 if any claim satisfies heuristic j.

Precision (weighted focus), per claim i:
    - matches any negative heuristic -> false positive, weight = max matched negative w_j
      (a violation dominates, even if the claim also matches a positive heuristic)
    - else matches a positive heuristic -> true positive, weight = max matched positive w_j
    - else unmatched -> false positive with weight 1.0 in "strict" mode, ignored in "lenient"
    P = TP / (TP + FP)

F-beta
    F = (1 + b^2) * P * R / (b^2 * P + R)    (0 when P = R = 0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Mode = Literal["strict", "lenient"]


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    fbeta: float
    tp_weight: float
    fp_weight: float
    covered: np.ndarray  # bool, shape (k,) - True where any claim matched the heuristic


def fbeta(precision: float, recall: float, beta: float = 1.0) -> float:
    if beta <= 0:
        raise ValueError("beta must be > 0 (beta > 1 favours recall, beta < 1 favours precision).")
    if precision == 0 and recall == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def weighted_recall(matrix: np.ndarray, weights: np.ndarray, positive: np.ndarray) -> float:
    covered = matrix.astype(bool).any(axis=0)
    denom = weights[positive].sum()
    if denom == 0:
        return 0.0
    return float((weights * covered)[positive].sum() / denom)


def weighted_precision(
    matrix: np.ndarray, weights: np.ndarray, positive: np.ndarray, mode: Mode = "strict"
) -> tuple[float, float, float]:
    """Return (precision, tp_weight, fp_weight)."""
    tp = fp = 0.0
    negative = ~positive
    for row in matrix.astype(bool):
        neg_hits = row & negative
        pos_hits = row & positive
        if neg_hits.any():
            fp += float(weights[neg_hits].max())
        elif pos_hits.any():
            tp += float(weights[pos_hits].max())
        elif mode == "strict":
            fp += 1.0
    total = tp + fp
    return (tp / total if total else 0.0), tp, fp


def score_matrix(
    matrix: np.ndarray,
    weights: np.ndarray,
    positive: np.ndarray,
    beta: float = 1.0,
    mode: Mode = "strict",
) -> Scores:
    """Score a (n_claims, n_heuristics) 0/1 matrix."""
    matrix = np.asarray(matrix)
    weights = np.asarray(weights, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    if matrix.ndim != 2 or len({matrix.shape[1], weights.shape[0], positive.shape[0]}) != 1:
        raise ValueError(
            f"Shape mismatch: matrix {matrix.shape}, weights {weights.shape}, "
            f"positive {positive.shape}"
        )
    if mode not in ("strict", "lenient"):
        raise ValueError(f"mode must be 'strict' or 'lenient', got {mode!r}")

    covered = matrix.astype(bool).any(axis=0)  # shape (k,) even when there are 0 claims
    r = weighted_recall(matrix, weights, positive)
    p, tp, fp = weighted_precision(matrix, weights, positive, mode)
    return Scores(
        precision=p, recall=r, fbeta=fbeta(p, r, beta), tp_weight=tp, fp_weight=fp, covered=covered
    )
