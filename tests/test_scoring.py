import numpy as np
import pytest

from effishint.scoring import fbeta, score_matrix

POS = np.array([True, True, False])  # two positive heuristics, one negative
W = np.array([1.0, 1.0, 1.0])


def test_perfect_response():
    m = np.array([[1, 0, 0], [0, 1, 0]])
    s = score_matrix(m, W, POS)
    assert s.precision == 1.0 and s.recall == 1.0 and s.fbeta == 1.0


def test_partial_coverage():
    m = np.array([[1, 0, 0]])
    s = score_matrix(m, W, POS)
    assert s.precision == 1.0
    assert s.recall == pytest.approx(0.5)
    assert s.fbeta == pytest.approx(2 * 0.5 / 1.5)


def test_strict_vs_lenient_unmatched_claims():
    m = np.array([[1, 0, 0], [0, 0, 0]])
    assert score_matrix(m, W, POS, mode="strict").precision == pytest.approx(0.5)
    assert score_matrix(m, W, POS, mode="lenient").precision == 1.0


def test_negative_heuristic_dominates_positive():
    m = np.array([[1, 0, 1]])  # claim satisfies a positive AND a negative heuristic
    s = score_matrix(m, W, POS)
    assert s.precision == 0.0
    assert s.recall == pytest.approx(0.5)  # it still covers the positive heuristic


def test_weights_affect_recall_and_precision():
    w = np.array([3.0, 1.0, 2.0])
    m = np.array([[1, 0, 0], [0, 0, 1]])
    s = score_matrix(m, w, POS)
    assert s.recall == pytest.approx(3 / 4)
    assert s.precision == pytest.approx(3 / (3 + 2))


def test_no_claims_scores_zero():
    s = score_matrix(np.zeros((0, 3)), W, POS)
    assert (s.precision, s.recall, s.fbeta) == (0.0, 0.0, 0.0)
    assert s.covered.shape == (3,)


def test_beta_tradeoff():
    p, r = 1.0, 0.5
    assert fbeta(p, r, beta=2.0) < fbeta(p, r, beta=1.0) < fbeta(p, r, beta=0.5)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        fbeta(0.5, 0.5, beta=0)
    with pytest.raises(ValueError):
        score_matrix(np.zeros((1, 2)), W, POS)
    with pytest.raises(ValueError):
        score_matrix(np.zeros((1, 3)), W, POS, mode="loose")
