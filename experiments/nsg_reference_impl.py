"""Validate the reference NSG implementation (``src/nsg.py``) against synthetic
data where ground-truth faithfulness is known exactly by construction.

``src/nsg.py::synthetic_parity_faithfulness_task`` builds a synthetic
"reference model" whose answer is the parity of a secret subset of input
bits, and a synthetic "explanation" that reveals the true answer with
probability exactly ``alpha`` per example and is uninformative otherwise. By
construction (see that function's docstring for the algebra), NSG measured
on this task should recover alpha exactly, up to sampling noise, for any
alpha in [0, 1] and regardless of class balance.

This script is the human-readable companion to ``tests/test_nsg.py``: the
tests assert the three specific properties Mayne et al.'s NSG needs to have
(zero when uninformative, ~1 when fully determining, invariant to class
relabeling); this script sweeps alpha finely and prints/plots the recovered
value against the true value across the whole range, which is a stronger
check than the three tests' point checks alone.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.nsg import compute_nsg, synthetic_parity_faithfulness_task  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def run_alpha_sweep(alphas: list[float], n_per_alpha: int, n_reps: int, seed: int) -> pd.DataFrame:
    """For each alpha, run n_reps independent draws and report mean/std recovered NSG."""
    rng = np.random.default_rng(seed)
    rows = []
    for alpha in alphas:
        rep_seeds = rng.integers(0, 1_000_000, size=n_reps)
        nsgs = np.array(
            [
                synthetic_parity_faithfulness_task(alpha=alpha, n=n_per_alpha, seed=int(s)).nsg
                for s in rep_seeds
            ]
        )
        rows.append(
            {
                "alpha_true": alpha,
                "nsg_mean": float(nsgs.mean()),
                "nsg_std": float(nsgs.std()),
                "abs_error": float(abs(nsgs.mean() - alpha)),
                "n_reps": n_reps,
                "n_per_rep": n_per_alpha,
            }
        )
    return pd.DataFrame(rows)


def check_relabeling_invariance(seed: int) -> bool:
    """Direct, printable check that permuting the answer-class labels does not
    change NSG -- the same property tests/test_nsg.py asserts, run here so
    this script's console output is self-contained evidence, not just a claim.

    The "unrevealed" fallback prediction must be a fixed majority-class
    guess, not a deterministic flip of the truth -- flipping is
    anti-informative rather than uninformative and can swing NSG negative,
    which would make this a bad relabeling check (relabeling a negative,
    noisy NSG can spuriously "pass" for the wrong reason).
    """
    rng = np.random.default_rng(seed)
    n = 2000
    ref = rng.integers(0, 2, size=n)
    majority = int(np.round(np.mean(ref)))
    reveal = rng.random(n) < 0.4
    with_exp = np.where(reveal, ref, majority)
    without_exp = np.full(n, majority)

    original = compute_nsg(ref.tolist(), with_exp.tolist(), without_exp.tolist())

    label_map = {0: "class-A", 1: "class-B"}
    relabeled = compute_nsg(
        [label_map[v] for v in ref],
        [label_map[v] for v in with_exp],
        [label_map[v] for v in without_exp],
    )
    return bool(np.isclose(original.nsg, relabeled.nsg))


def save_recovery_plot(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.errorbar(
        df["alpha_true"], df["nsg_mean"], yerr=df["nsg_std"], fmt="o-", capsize=3, label="measured NSG"
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="y = x (exact recovery)")
    ax.set_xlabel("true faithfulness (alpha, by construction)")
    ax.set_ylabel("measured NSG")
    ax.set_title("NSG reference implementation: recovery on synthetic parity task")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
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
        help="Exercise the full code path on 10 samples per alpha in under 5 seconds.",
    )
    args = parser.parse_args()

    if args.dry_run:
        alphas = [0.0, 0.5, 1.0]
        n_per_alpha, n_reps = 10, 2
    else:
        alphas = [round(a, 1) for a in np.linspace(0.0, 1.0, 11)]
        n_per_alpha, n_reps = 4000, 8

    df = run_alpha_sweep(alphas, n_per_alpha, n_reps, args.seed)

    pd.set_option("display.width", 120)
    print("\n=== nsg_reference_impl: recovered NSG vs. true synthetic faithfulness (alpha) ===\n")
    print(
        df.to_string(
            index=False,
            formatters={
                "alpha_true": "{:.2f}".format,
                "nsg_mean": "{:.4f}".format,
                "nsg_std": "{:.4f}".format,
                "abs_error": "{:.4f}".format,
            },
        )
    )
    max_err = df["abs_error"].max()
    print(f"\nMax |mean NSG - alpha| across sweep: {max_err:.4f}")

    zero_row = df.loc[df["alpha_true"] == 0.0].iloc[0]
    one_row = df.loc[df["alpha_true"] == 1.0].iloc[0]
    relabel_ok = check_relabeling_invariance(args.seed)

    print("\n--- validation checks (mirrored formally in tests/test_nsg.py) ---")
    print(f"NSG ~ 0 when explanation uninformative (alpha=0): mean={zero_row['nsg_mean']:.4f} -> "
          f"{'PASS' if abs(zero_row['nsg_mean']) < 0.05 else 'FAIL'}")
    print(f"NSG -> 1 when explanation fully determines the answer (alpha=1): mean={one_row['nsg_mean']:.4f} -> "
          f"{'PASS' if one_row['nsg_mean'] > 0.95 else 'FAIL'}")
    print(f"NSG invariant to relabeling of answer classes: {'PASS' if relabel_ok else 'FAIL'}")

    out_path = RESULTS_DIR / "nsg_reference_impl.png"
    save_recovery_plot(df, out_path)
    print(f"\nSaved recovery plot to {out_path}")


if __name__ == "__main__":
    main()
