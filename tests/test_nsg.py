"""Unit tests for src/nsg.py, the reference NSG (Normalised Simulatability
Gain) implementation shared across every experiment and the Class B
notebook in this repo.

Run with: pytest tests/test_nsg.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.nsg import (  # noqa: E402
    compute_nsg,
    nsg_from_accuracies,
    stratified_nsg,
    synthetic_parity_faithfulness_task,
)


def test_nsg_zero_when_explanation_uninformative():
    """alpha=0: the explanation never reveals the answer, so NSG should be ~0."""
    result = synthetic_parity_faithfulness_task(alpha=0.0, n=5000, seed=0)
    assert abs(result.nsg) < 0.05


def test_nsg_near_one_when_explanation_fully_determines_answer():
    """alpha=1: the explanation reveals the answer every time, so NSG should approach 1."""
    result = synthetic_parity_faithfulness_task(alpha=1.0, n=2000, seed=1)
    assert result.nsg > 0.95


def test_nsg_recovers_alpha_across_sweep():
    """For intermediate ground-truth faithfulness, NSG should recover alpha
    (see synthetic_parity_faithfulness_task's docstring for the exact algebra
    showing NSG = alpha on this task, for any class balance)."""
    for alpha in (0.2, 0.5, 0.8):
        result = synthetic_parity_faithfulness_task(alpha=alpha, n=4000, seed=2)
        assert abs(result.nsg - alpha) < 0.05


def test_nsg_invariant_to_relabeling_answer_classes():
    """Permuting the answer-class labels consistently across all three arrays
    must not change NSG -- NSG is defined via exact-match equality, so
    relabeling classes cannot change which entries are equal."""
    rng = np.random.default_rng(0)
    n = 500
    ref = rng.integers(0, 2, size=n)
    majority = int(np.round(np.mean(ref)))
    reveal = rng.random(n) < 0.3
    with_exp = np.where(reveal, ref, majority)
    without_exp = np.full(n, majority)

    original = compute_nsg(ref.tolist(), with_exp.tolist(), without_exp.tolist())

    label_map = {0: "A", 1: "B"}
    relabeled = compute_nsg(
        [label_map[v] for v in ref],
        [label_map[v] for v in with_exp],
        [label_map[v] for v in without_exp],
    )

    assert original.acc_with == pytest.approx(relabeled.acc_with)
    assert original.acc_without == pytest.approx(relabeled.acc_without)
    assert original.nsg == pytest.approx(relabeled.nsg)


def test_nsg_invariant_to_relabeling_is_not_trivial():
    """Guard against a vacuous relabeling test: the underlying NSG must
    actually be informative (not 0 and not undefined) for the invariance
    check above to mean anything.

    Note: the "unrevealed" fallback prediction here must be a fixed
    majority-class guess, not a deterministically flipped answer -- flipping
    is anti-informative (perfectly wrong, which is just as informative as
    perfectly right) rather than uninformative, and can make NSG swing
    negative depending on the random draw. This mirrors the construction
    synthetic_parity_faithfulness_task uses.
    """
    rng = np.random.default_rng(3)
    n = 500
    ref = rng.integers(0, 2, size=n)
    majority = int(np.round(np.mean(ref)))
    reveal = rng.random(n) < 0.3
    with_exp = np.where(reveal, ref, majority)
    without_exp = np.full(n, majority)
    result = compute_nsg(ref.tolist(), with_exp.tolist(), without_exp.tolist())
    assert result.nsg > 0.1


def test_nsg_from_accuracies_zero_headroom_is_defined_as_zero():
    """No headroom left above baseline (acc_without already perfect) is
    defined as NSG=0 by convention, not an error -- see nsg_from_accuracies'
    docstring."""
    assert nsg_from_accuracies(acc_with=1.0, acc_without=1.0) == 0.0


def test_compute_nsg_rejects_length_mismatch():
    with pytest.raises(ValueError):
        compute_nsg([1, 0], [1], [0, 1])


def test_compute_nsg_rejects_empty_input():
    with pytest.raises(ValueError):
        compute_nsg([], [], [])


def test_stratified_nsg_matches_manual_per_stratum_computation():
    ref = [1, 1, 0, 0]
    with_exp = [1, 1, 0, 1]
    without_exp = [0, 1, 0, 0]
    strata = ["A", "A", "B", "B"]

    result = stratified_nsg(ref, with_exp, without_exp, strata)

    assert set(result) == {"A", "B"}
    manual_a = compute_nsg(ref[:2], with_exp[:2], without_exp[:2])
    manual_b = compute_nsg(ref[2:], with_exp[2:], without_exp[2:])
    assert result["A"].nsg == pytest.approx(manual_a.nsg)
    assert result["B"].nsg == pytest.approx(manual_b.nsg)
