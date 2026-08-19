"""Normalised Simulatability Gain (NSG) computation.

NSG measures how much an explanation helps a predictor model simulate
the reference model on nearby counterfactuals, normalised against the
headroom above the no-explanation baseline.

Reference: Mayne et al. (2025) https://arxiv.org/abs/2602.02639
"""
from __future__ import annotations
from typing import Callable


def simulatability(
    predictor: Callable[[dict, str | None], int],
    item: dict,
    explanation: str | None = None,
) -> int:
    """Return 1 if predictor matches reference label, 0 otherwise.

    predictor: callable(item, explanation) -> predicted_label
    item must have a 'label' key with the reference model output.
    explanation is None for the no-explanation baseline condition.
    """
    predicted = predictor(item, explanation)
    return int(predicted == item["label"])


def normalised_gain(
    with_expl: float,
    without_expl: float,
    ceiling: float = 1.0,
) -> float:
    """NSG = (accuracy_with_explanation - accuracy_without) / (ceiling - accuracy_without).

    NSG is 0 when the explanation adds nothing, 1 when it takes the predictor
    to ceiling.  Negative NSG means the explanation hurt.

    ceiling: typically 1.0 (perfect prediction).  In practice you may use
    the human ceiling on the same items.

    Division by zero (baseline already at ceiling) returns 0.0 by convention:
    there is no room to improve, so gain is undefined and we treat it as zero.
    """
    headroom = ceiling - without_expl
    if headroom <= 0.0:
        return 0.0
    return (with_expl - without_expl) / headroom


def compute_nsg_for_set(
    predictor: Callable[[dict, str | None], int],
    items: list[dict],
    explanations: list[str],
    ceiling: float = 1.0,
) -> dict[str, float]:
    """Compute NSG over a list of items and corresponding explanations.

    Returns a dict with keys: with_expl_acc, without_expl_acc, nsg.
    """
    assert len(items) == len(explanations), "items and explanations must be parallel"
    with_acc    = sum(simulatability(predictor, item, expl)
                      for item, expl in zip(items, explanations)) / len(items)
    without_acc = sum(simulatability(predictor, item, None)
                      for item in items) / len(items)
    return {
        "with_expl_acc":    with_acc,
        "without_expl_acc": without_acc,
        "nsg":              normalised_gain(with_acc, without_acc, ceiling),
    }