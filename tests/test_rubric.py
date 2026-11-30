import numpy as np
import pytest
from pydantic import ValidationError

from effishint import Heuristic, Rubric


def H(id, **kw):
    return Heuristic(id=id, description=f"The claim does {id}.", **kw)


def test_weights_normalised_scale_invariant():
    a = Rubric(heuristics=[H("a", weight=2), H("b", weight=1), H("c", weight=1)])
    b = Rubric(heuristics=[H("a", weight=0.5), H("b", weight=0.25), H("c", weight=0.25)])
    np.testing.assert_allclose(a.weights(), b.weights())
    assert a.weights().mean() == pytest.approx(1.0)


def test_unused_negative_heuristic_does_not_change_score():
    from effishint.scoring import score_matrix

    pos = [H("a", weight=2), H("b", weight=1)]
    # One matching claim per positive heuristic plus one unmatched (strict-mode FP) claim.
    m = np.array([[1, 0], [0, 1], [0, 0]])
    base = Rubric(heuristics=pos)
    base_f = score_matrix(m, base.weights(), base.positive_mask).fbeta
    for neg_w in (1.0, 3.0, 10.0):
        r = Rubric(heuristics=[*pos, H("n", weight=neg_w, polarity="negative")])
        m_neg = np.hstack([m, np.zeros((3, 1), dtype=int)])
        assert score_matrix(m_neg, r.weights(), r.positive_mask).fbeta == pytest.approx(base_f)


def test_weighting_schemes():
    hs = [H("a", weight=5, priority="critical"), H("b", weight=1, priority="low")]
    assert list(Rubric(heuristics=hs, weighting="uniform").raw_weights()) == [1.0, 1.0]
    assert list(Rubric(heuristics=hs, weighting="explicit").raw_weights()) == [5.0, 1.0]
    assert list(Rubric(heuristics=hs, weighting="priority").raw_weights()) == [3.0, 1.0]
    custom = Rubric(heuristics=hs, weighting=lambda h: len(h.id) + 1)
    assert list(custom.raw_weights()) == [2.0, 2.0]


def test_priority_scheme_requires_priorities():
    with pytest.raises(ValidationError):
        Rubric(heuristics=[H("a", priority="high"), H("b")], weighting="priority")


def test_duplicate_ids_rejected():
    with pytest.raises(ValidationError):
        Rubric(heuristics=[H("a"), H("a")])


def test_needs_a_positive_heuristic():
    with pytest.raises(ValidationError):
        Rubric(heuristics=[H("a", polarity="negative")])


def test_custom_weight_must_be_positive():
    r = Rubric(heuristics=[H("a")], weighting=lambda h: 0)
    with pytest.raises(ValueError):
        r.weights()


def test_from_yaml(tmp_path):
    pytest.importorskip("yaml")
    p = tmp_path / "r.yaml"
    p.write_text(
        "weighting: explicit\n"
        "heuristics:\n"
        "  - id: cites_source\n"
        "    description: The claim cites a source.\n"
        "    weight: 2\n"
        "  - id: dosage\n"
        "    description: The claim gives a dosage.\n"
        "    polarity: negative\n"
    )
    r = Rubric.from_yaml(p)
    assert r.ids == ["cites_source", "dosage"]
    assert list(r.positive_mask) == [True, False]


def test_examples_in_rubric_order_and_optional():
    r = Rubric(heuristics=[H("a", example="Example A."), H("b"), H("c", example="Example C.")])
    assert r.examples == ["Example A.", "Example C."]
    assert Rubric(heuristics=[H("a")]).examples == []


def test_empty_example_rejected():
    with pytest.raises(ValidationError):
        H("a", example="")
