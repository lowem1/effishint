"""effishint: score LLM responses against a heuristic rubric with a weighted F-beta."""

from .result import EffishintResult, HeuristicReport
from .rubric import Heuristic, Rubric
from .scoring import Scores, fbeta, score_matrix

__all__ = [
    "Effishint",
    "EffishintResult",
    "Heuristic",
    "HeuristicReport",
    "Rubric",
    "Scores",
    "fbeta",
    "score_matrix",
]
__version__ = "0.0.1"


def __getattr__(name: str):
    # Import the RAGAS-backed metric lazily so rubric/scoring work without loading RAGAS.
    if name == "Effishint":
        from .metric import Effishint

        return Effishint
    raise AttributeError(f"module 'effishint' has no attribute {name!r}")
