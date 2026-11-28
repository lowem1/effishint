"""Result container for a single effishint evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class HeuristicReport:
    id: str
    polarity: str
    weight: float  # normalised weight
    covered: bool
    matched_claims: list[int]
    recall_contribution: float  # share of recall this heuristic provides (positive only)


@dataclass
class EffishintResult:
    score: float
    precision: float
    recall: float
    beta: float
    mode: str
    claims: list[str]
    heuristic_ids: list[str]
    matrix: np.ndarray  # (n_claims, n_heuristics), uint8 0/1
    reasons: list[list[str]]  # reasons[claim][heuristic]
    heuristics: list[HeuristicReport] = field(default_factory=list)
    note: str | None = None

    @property
    def nonzero(self) -> list[tuple[int, int]]:
        """Sparse view: (claim_index, heuristic_index) pairs where the verdict is 1."""
        return [(int(i), int(j)) for i, j in zip(*np.nonzero(self.matrix), strict=True)]

    @property
    def uncovered(self) -> list[str]:
        """Heuristics no claim matched. Repeatedly empty columns often signal a holistic
        or badly worded heuristic."""
        return [h.id for h in self.heuristics if not h.covered]

    def summary(self) -> str:
        parts = [
            f"F{self.beta:g}={self.score:.3f} (P={self.precision:.3f}, R={self.recall:.3f}, "
            f"mode={self.mode}, claims={len(self.claims)})"
        ]
        if self.uncovered:
            parts.append(f"uncovered: {', '.join(self.uncovered)}")
        if self.note:
            parts.append(self.note)
        return "; ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "precision": self.precision,
            "recall": self.recall,
            "beta": self.beta,
            "mode": self.mode,
            "claims": self.claims,
            "heuristic_ids": self.heuristic_ids,
            "matrix": self.matrix.tolist(),
            "reasons": self.reasons,
            "heuristics": [h.__dict__ for h in self.heuristics],
            "note": self.note,
        }
