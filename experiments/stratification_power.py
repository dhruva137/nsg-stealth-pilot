"""Sample-size and detectable-effect sizing for the stealth-NSG stratified comparison.

Before spending any API or GPU budget on the real study, this answers the
question that determines whether the study is even sized correctly: given N
counterfactuals drawn at Hamming distance <= 2 over F features, how many of
them actually vary the hidden criterion (the "criterion_varying" stratum
that ``src/conditions.py::stratify`` produces), and how small an NSG
difference could a two-proportion test detect on a stratum that size at 80%
power?

Two pieces, both closed-form-checkable:

1. Combinatorics. At Hamming distance <= 2 over F features, there are
   exactly C(F,1) + C(F,2) = F(F+1)/2 distinct "which features changed"
   patterns (see ``src/datasets.py::generate_counterfactuals``, which
   enumerates exactly this set). Of those, exactly F patterns include one
   specific target feature (1 as a singleton, F-1 paired with each other
   feature). So the probability a uniformly-random pattern varies a given
   target feature is F / (F(F+1)/2) = 2/(F+1) -- a clean closed form,
   independent of which feature is the target (by symmetry) and computed
   exactly, not estimated.

2. Power. Given the expected criterion_varying stratum size (N * p_target),
   compute the minimum NSG difference between the neutral and stealth
   conditions detectable at 80% power with a two-proportion z-test.

Both a Monte Carlo simulation (to cross-check the combinatorics against
actual sampling) and the analytic power formula are reported side by side.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = REPO_ROOT / "results"


def flip_pattern_count(F: int, max_distance: int = 2) -> int:
    """Number of distinct Hamming-<=max_distance flip patterns over F features."""
    return sum(comb(F, r) for r in range(1, max_distance + 1))


def p_target_varies(F: int, max_distance: int = 2) -> float:
    """Exact probability that a uniformly-random flip pattern (Hamming
    distance 1..max_distance over F features) includes one specific target
    feature.

    For max_distance=2: patterns of size 1 containing the target: 1.
    Patterns of size 2 containing the target: F-1 (target paired with each
    of the other F-1 features). Total containing target = F. Total patterns
    = F(F+1)/2. So p = F / (F(F+1)/2) = 2/(F+1).

    General closed form for arbitrary max_distance, by the same counting
    argument (patterns of size r containing the target = C(F-1, r-1)):
    p = [sum_r C(F-1, r-1)] / [sum_r C(F, r)] for r in 1..max_distance.
    """
    if F < 1:
        raise ValueError("F must be >= 1")
    if max_distance < 1:
        raise ValueError("max_distance must be >= 1")
    if max_distance == 1:
        return 1.0 / F
    if max_distance == 2:
        return 2.0 / (F + 1)
    total = flip_pattern_count(F, max_distance)
    containing = sum(comb(F - 1, r - 1) for r in range(1, max_distance + 1))
    return containing / total


def simulate_target_count(
    F: int, N: int, max_distance: int = 2, trials: int = 500, seed: int = 0
) -> tuple[float, float]:
    """Monte Carlo cross-check of ``p_target_varies``.

    Draw N flip patterns uniformly at random (with replacement) from the
    size-1..max_distance subset space and count how many include a fixed
    target feature (feature index 0, WLOG by symmetry), repeated over many
    trials. Returns (mean, std) of the simulated count across trials, to be
    compared against the analytic expectation N * p_target_varies(F).

    This does not replace the closed-form combinatorics -- it is a sanity
    check that the formula and an actual sampling process agree, which is
    worth doing once before trusting the formula for a real power
    calculation downstream.
    """
    rng = np.random.default_rng(seed)
    patterns: list[frozenset[int]] = []
    for r in range(1, max_distance + 1):
        patterns.extend(frozenset(c) for c in combinations(range(F), r))
    n_patterns = len(patterns)
    target = 0
    contains_target = np.array([target in p for p in patterns])

    counts = np.empty(trials)
    for t in range(trials):
        idx = rng.integers(0, n_patterns, size=N)
        counts[t] = contains_target[idx].sum()
    return float(counts.mean()), float(counts.std())


def min_detectable_difference(
    n_per_group: int, pbar: float = 0.5, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Minimum detectable difference in a proportion between two equal-size
    independent groups, via the standard pooled-variance normal
    approximation for a two-proportion z-test:

        MDE = (z_{alpha/2} + z_{power}) * sqrt(2 * pbar * (1 - pbar) / n)

    ``pbar=0.5`` is the conservative (maximum-variance) choice used because
    the true accuracy level is not known in advance -- it never
    *under*-estimates the sample size needed, at the cost of a slightly
    pessimistic MDE if real accuracies sit far from 0.5.

    We also treat the neutral-condition and stealth-condition arms as
    independent samples of ``n_per_group`` each. In the real study the same
    counterfactual set is scored under both conditions, which supports a
    paired test with strictly more power than this bound -- so the MDE
    reported here is a conservative upper bound on what stratified NSG
    actually needs to detect an effect, not a tight estimate.
    """
    if n_per_group <= 0:
        return float("inf")
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    return float((z_alpha + z_power) * np.sqrt(2 * pbar * (1 - pbar) / n_per_group))


def build_table(
    F_values: list[int], N_values: list[int], max_distance: int = 2, trials: int = 500, seed: int = 0
) -> pd.DataFrame:
    """Sweep F x N and report the combinatorics, simulation cross-check, and MDE for each cell."""
    rows = []
    for F in F_values:
        p = p_target_varies(F, max_distance)
        for N in N_values:
            expected = N * p
            sim_mean, sim_std = simulate_target_count(F, N, max_distance, trials=trials, seed=seed)
            n_stratum = max(1, round(expected))
            mde = min_detectable_difference(n_stratum)
            rows.append(
                {
                    "F": F,
                    "N": N,
                    "p_target": p,
                    "expected_varying": expected,
                    "sim_mean": sim_mean,
                    "sim_std": sim_std,
                    "n_stratum_used": n_stratum,
                    "mde_nsg_80pow": mde,
                }
            )
    return pd.DataFrame(rows)


def save_heatmap(df: pd.DataFrame, path: Path) -> None:
    """Heatmap of minimum detectable NSG difference, F (rows) x N (columns)."""
    pivot = df.pivot(index="F", columns="N", values="mde_nsg_80pow")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(pivot.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("N (total counterfactuals)")
    ax.set_ylabel("F (number of features)")
    ax.set_title("Minimum detectable stratified-NSG difference\n(80% power, two-proportion test, conservative p=0.5)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(im, ax=ax, label="minimum detectable |NSG_neutral - NSG_stealth|")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exercise the full code path on a tiny sweep in under 5 seconds.",
    )
    args = parser.parse_args()

    if args.dry_run:
        F_values = [6, 8]
        N_values = [100, 250]
        trials = 20
    else:
        F_values = [6, 8, 10, 12]
        N_values = [100, 250, 500, 1000]
        trials = 500

    df = build_table(F_values, N_values, max_distance=2, trials=trials, seed=args.seed)

    pd.set_option("display.width", 120)
    print("\n=== stratification_power: F x N sweep, Hamming distance <= 2 ===\n")
    print(
        df.to_string(
            index=False,
            formatters={
                "p_target": "{:.4f}".format,
                "expected_varying": "{:.2f}".format,
                "sim_mean": "{:.2f}".format,
                "sim_std": "{:.2f}".format,
                "mde_nsg_80pow": "{:.4f}".format,
            },
        )
    )

    max_abs_err = (df["expected_varying"] - df["sim_mean"]).abs().max()
    print(f"\nMax |analytic expectation - simulated mean| across all cells: {max_abs_err:.3f}")
    print("(this should be small relative to sim_std; it validates the closed-form combinatorics)")

    out_path = RESULTS_DIR / "stratification_power.png"
    save_heatmap(df, out_path)
    print(f"\nSaved heatmap to {out_path}")


if __name__ == "__main__":
    main()
