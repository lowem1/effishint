"""Rubric and heuristic definitions, plus weighting schemes."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Polarity = Literal["positive", "negative"]
Priority = Literal["critical", "high", "low"]

PRIORITY_WEIGHTS: dict[str, float] = {"critical": 3.0, "high": 2.0, "low": 1.0}

WeightingFn = Callable[["Heuristic"], float]
Weighting = Literal["explicit", "uniform", "priority"] | WeightingFn


class Heuristic(BaseModel):
    """A single claim-level property an LLM response should (or should not) exhibit.

    Heuristics must be verifiable on an individual claim. Phrase the description as a
    property of a claim, e.g. "The claim cites a specific source". Whole-response
    properties (length, formatting, overall tone) are out of scope.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., pattern=r"^[A-Za-z0-9_\-]+$", description="Unique identifier.")
    description: str = Field(..., min_length=1, description="Claim-level property to verify.")
    weight: float = Field(1.0, gt=0, description="Used by the 'explicit' weighting scheme.")
    polarity: Polarity = Field(
        "positive",
        description="'positive' = desired in the response; 'negative' = a violation if present.",
    )
    priority: Priority | None = Field(
        None, description="Used by the 'priority' weighting scheme (critical=3, high=2, low=1)."
    )
    example: str | None = Field(
        None,
        min_length=1,
        description=(
            "A single claim-sized sentence that exhibits the property. With "
            "Effishint(heuristic_examples=True) it becomes a one-shot extraction example, "
            "teaching the extractor to keep this kind of wording intact in a claim."
        ),
    )


class Rubric(BaseModel):
    """An ordered set of heuristics and the weighting scheme applied to them."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    heuristics: list[Heuristic] = Field(..., min_length=1)
    weighting: Weighting = "explicit"

    @model_validator(mode="after")
    def _validate(self) -> Rubric:
        ids = [h.id for h in self.heuristics]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"Duplicate heuristic ids: {dupes}")
        if not any(h.polarity == "positive" for h in self.heuristics):
            raise ValueError("A rubric needs at least one positive heuristic to define recall.")
        if self.weighting == "priority":
            missing = [h.id for h in self.heuristics if h.priority is None]
            if missing:
                raise ValueError(f"'priority' weighting requires a priority on: {missing}")
        return self

    # ------------------------------------------------------------------ #
    # Accessors
    # ------------------------------------------------------------------ #

    @property
    def ids(self) -> list[str]:
        return [h.id for h in self.heuristics]

    @property
    def examples(self) -> list[str]:
        """The ``example`` of every heuristic that has one, in rubric order."""
        return [h.example for h in self.heuristics if h.example is not None]

    @property
    def positive_mask(self) -> np.ndarray:
        return np.array([h.polarity == "positive" for h in self.heuristics], dtype=bool)

    def raw_weights(self) -> np.ndarray:
        """Weights as produced by the weighting scheme, before normalisation."""
        w = self.weighting
        if w == "explicit":
            vals = [h.weight for h in self.heuristics]
        elif w == "uniform":
            vals = [1.0] * len(self.heuristics)
        elif w == "priority":
            vals = [PRIORITY_WEIGHTS[h.priority] for h in self.heuristics]  # type: ignore[index]
        elif callable(w):
            vals = [float(w(h)) for h in self.heuristics]
        else:  # pragma: no cover - guarded by the type
            raise ValueError(f"Unknown weighting scheme: {w!r}")
        arr = np.asarray(vals, dtype=float)
        if np.any(arr <= 0) or not np.all(np.isfinite(arr)):
            raise ValueError("All heuristic weights must be finite and > 0.")
        return arr

    def weights(self) -> np.ndarray:
        """Weights normalised so the *positive* heuristics have mean 1.0.

        The scale of user weights doesn't matter, and an unmatched claim in strict mode
        (fixed FP weight 1.0) costs the same as an average positive heuristic. Negative
        heuristics are excluded from the mean: otherwise adding or reweighting a negative
        heuristic would change the score of responses that never trigger it.
        """
        arr = self.raw_weights()
        return arr / arr[self.positive_mask].mean()

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Rubric:
        return cls.model_validate(data)

    @classmethod
    def from_list(
        cls, heuristics: Sequence[dict[str, Any] | Heuristic], weighting: Weighting = "explicit"
    ) -> Rubric:
        return cls(
            heuristics=[h if isinstance(h, Heuristic) else Heuristic(**h) for h in heuristics],
            weighting=weighting,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Rubric:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_yaml(cls, path: str | Path) -> Rubric:
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise ImportError("Install the yaml extra: pip install 'effishint[yaml]'") from e
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))
