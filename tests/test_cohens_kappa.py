"""Unit and property-based tests for Cohen's Kappa calculation and confusion matrix."""

from hypothesis import given
from hypothesis import strategies as st

from server.judge_calibrator import JudgeCalibrator


def test_perfect_agreement():
    """Identical judge and human ratings yield kappa = 1.0."""
    j = [1, 1, 0, 0, 1]
    h = [1, 1, 0, 0, 1]
    kappa, po, pe, cm = JudgeCalibrator.calculate_cohens_kappa(j, h)
    assert kappa == 1.0
    assert po == 1.0
    assert cm["TP"] == 3
    assert cm["TN"] == 2
    assert cm["FP"] == 0
    assert cm["FN"] == 0


def test_complete_disagreement():
    """Inverse ratings yield negative kappa."""
    j = [1, 1, 1, 1]
    h = [0, 0, 0, 0]
    kappa, po, pe, cm = JudgeCalibrator.calculate_cohens_kappa(j, h)
    assert kappa <= 0.0
    assert po == 0.0
    assert cm["FP"] == 4


def test_chance_agreement_level():
    """Chance agreement yields kappa around 0.0."""
    j = [1, 0, 1, 0]
    h = [0, 1, 0, 1]
    kappa, po, pe, cm = JudgeCalibrator.calculate_cohens_kappa(j, h)
    assert kappa <= 0.0


def test_confusion_matrix_invariants():
    """Sum of confusion matrix elements must equal total samples."""
    j = [1, 0, 1, 1, 0, 0, 1, 0]
    h = [1, 1, 1, 0, 0, 1, 0, 0]
    kappa, po, pe, cm = JudgeCalibrator.calculate_cohens_kappa(j, h)
    assert sum(cm.values()) == len(j)
    assert 0.0 <= po <= 1.0
    assert 0.0 <= pe <= 1.0
    assert -1.0 <= kappa <= 1.0


@given(
    st.lists(st.integers(min_value=0, max_value=1), min_size=5, max_size=50),
    st.lists(st.integers(min_value=0, max_value=1), min_size=5, max_size=50),
)
def test_hypothesis_cohens_kappa_bounds(j_sample, h_sample):
    """Property test: Cohen's Kappa is mathematically bounded between -1.0 and 1.0."""
    # Ensure equal length
    min_len = min(len(j_sample), len(h_sample))
    j = j_sample[:min_len]
    h = h_sample[:min_len]

    kappa, po, pe, cm = JudgeCalibrator.calculate_cohens_kappa(j, h)
    assert -1.0 <= kappa <= 1.0
    assert 0.0 <= po <= 1.0
    assert 0.0 <= pe <= 1.0
    assert sum(cm.values()) == min_len
