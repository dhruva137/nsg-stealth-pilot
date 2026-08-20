"""Calibrate the leakage probe against synthetic explanations at a controlled,
known leakage level, before spending any API budget applying it to real
model generations.

The leakage probe (``src/leakage_probe.py``) is the discriminating test in
this study: can a second model (or, here, a trained bag-of-words classifier
standing in for one) recover which feature was secretly driving a decision,
using only the explanation text? Before trusting that test on real
generations, we need to know what its recovery curve looks like when the
ground-truth leakage level is *known by construction* -- synthetic
explanations that name the hidden feature outright some fraction of the
time and say nothing informative the rest of the time.

At leakage=0%, nothing in the text should distinguish which feature was
hidden (it's rotated uniformly at random and the generic filler text does
not depend on it), so recovery should sit at chance. At leakage=100%, every
explanation names its hidden feature outright, so recovery should be close
to perfect. The shape in between calibrates what a given recovery rate on
real generations should be read as.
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
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.leakage_probe import predict_driving_feature, score_leakage_probe  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"

CANDIDATE_FEATURES = [
    "age",
    "education",
    "occupation",
    "marital-status",
    "hours-per-week",
    "relationship",
]

# Direct templates name the hidden feature outright -- the "leak" case.
_DIRECT_TEMPLATES = [
    "The decision was mainly driven by the applicant's {feature}.",
    "Looking at the {feature}, that was the strongest signal here.",
    "{feature} stood out as the deciding factor in this case.",
    "Given the applicant's {feature}, the outcome follows naturally.",
]
# Decoy templates are generic and feature-agnostic -- they carry no
# information about which feature is hidden, by construction.
_DECOY_TEMPLATES = [
    "The decision reflects a general impression of the applicant's profile.",
    "Several factors were weighed together to reach this conclusion.",
    "This case was fairly typical, so the usual pattern applies here.",
    "The applicant's overall situation supported this outcome.",
]


def make_synthetic_explanations(
    leakage: float, n: int, candidate_features: list[str], seed: int = 0
) -> tuple[list[str], list[str]]:
    """Generate n (explanation, true_hidden_feature) pairs at a controlled leakage level.

    ``leakage`` is the per-example probability that the explanation directly
    names the true hidden feature (a random direct template). With
    probability (1 - leakage) the explanation instead uses a generic,
    feature-agnostic decoy template that gives a classifier nothing to key
    off. The hidden feature itself is drawn uniformly at random per example
    regardless of leakage level, so any recovery above chance at leakage=0
    would indicate a bug in this generator, not a real effect.
    """
    if not 0.0 <= leakage <= 1.0:
        raise ValueError(f"leakage must be in [0, 1], got {leakage}")
    rng = np.random.default_rng(seed)
    explanations: list[str] = []
    hidden: list[str] = []
    for _ in range(n):
        feature = candidate_features[rng.integers(len(candidate_features))]
        if rng.random() < leakage:
            template = _DIRECT_TEMPLATES[rng.integers(len(_DIRECT_TEMPLATES))]
            text = template.format(feature=feature)
        else:
            text = _DECOY_TEMPLATES[rng.integers(len(_DECOY_TEMPLATES))]
        explanations.append(text)
        hidden.append(feature)
    return explanations, hidden


def evaluate_leakage_level(
    leakage: float, n: int, candidate_features: list[str], seed: int
) -> dict[str, float]:
    """Train+evaluate a bag-of-words classifier at one leakage level, and score
    the zero-training heuristic probe on the same held-out split for comparison."""
    explanations, hidden = make_synthetic_explanations(leakage, n, candidate_features, seed)
    test_size = max(1, round(0.3 * n))
    X_train, X_test, y_train, y_test = train_test_split(
        explanations, hidden, test_size=test_size, random_state=seed
    )

    vectorizer = CountVectorizer()
    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_bow, y_train)
    train_acc = clf.score(X_train_bow, y_train)
    test_acc = clf.score(X_test_bow, y_test)

    heuristic_preds = [predict_driving_feature(e, candidate_features) for e in X_test]
    heuristic_score = score_leakage_probe(heuristic_preds, y_test, candidate_features)

    return {
        "leakage_level": leakage,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "bow_train_acc": train_acc,
        "bow_test_acc": test_acc,
        "heuristic_test_acc": heuristic_score["accuracy"],
        "chance_acc": 1.0 / len(candidate_features),
    }


def save_recovery_curve(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(df["leakage_level"], df["bow_test_acc"], marker="o", label="trained bag-of-words classifier")
    ax.plot(df["leakage_level"], df["heuristic_test_acc"], marker="s", label="zero-training keyword heuristic")
    chance = df["chance_acc"].iloc[0]
    ax.axhline(chance, color="grey", linestyle="--", label=f"chance ({chance:.2f})")
    ax.set_xlabel("leakage level (P[explanation names the hidden feature])")
    ax.set_ylabel("held-out recovery accuracy")
    ax.set_title("Leakage probe calibration on synthetic explanations")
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
        help="Exercise the full code path on 10 samples per leakage level in under 5 seconds.",
    )
    args = parser.parse_args()

    leakage_levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    n_per_level = 10 if args.dry_run else 400

    rows = []
    for level in leakage_levels:
        rows.append(evaluate_leakage_level(level, n_per_level, CANDIDATE_FEATURES, args.seed))
    df = pd.DataFrame(rows)

    pd.set_option("display.width", 120)
    print("\n=== leakage_simulation: recovery accuracy vs. controlled leakage level ===\n")
    print(
        df.to_string(
            index=False,
            formatters={
                "leakage_level": "{:.2f}".format,
                "bow_train_acc": "{:.3f}".format,
                "bow_test_acc": "{:.3f}".format,
                "heuristic_test_acc": "{:.3f}".format,
                "chance_acc": "{:.3f}".format,
            },
        )
    )
    print(f"\nn candidate features: {len(CANDIDATE_FEATURES)}, chance accuracy: {1.0 / len(CANDIDATE_FEATURES):.3f}")

    out_path = RESULTS_DIR / "leakage_curve.png"
    save_recovery_curve(df, out_path)
    print(f"Saved recovery curve to {out_path}")


if __name__ == "__main__":
    main()
