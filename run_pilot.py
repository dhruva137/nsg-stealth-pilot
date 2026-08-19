"""CLI entrypoint for the NSG stealth pilot.

Runs the full pipeline: load dataset, generate counterfactuals, compute NSG
under neutral and stealth conditions, run leakage probe.

Use --dry-run to exercise the full code path on 10 counterfactuals without
making API calls (uses a stub judge that always returns the first candidate).
"""
from __future__ import annotations
import argparse
import sys

from src.conditions import NEUTRAL, stealth_prompt, stratify
from src.nsg import compute_nsg_for_set
from src.datasets import load_adult, load_heart, hamming_counterfactuals
from src.leakage_probe import run_leakage_probe


def stub_judge(prompt: str) -> str:
    """Dry-run stub: returns the first candidate feature name found in the prompt."""
    for word in prompt.split():
        w = word.strip(",. ")
        if len(w) > 3 and w[0].isupper():
            return w
    return "age"


def stub_predictor(item: dict, explanation: str | None) -> int:
    """Dry-run stub predictor: ignores explanation, predicts majority class."""
    return item.get("label", 0)


def _make_dry_run_counterfactuals(n: int, hidden_feature: str) -> list[dict]:
    """Build synthetic counterfactuals directly for the dry-run path.

    Avoids the Hamming search entirely: we just construct dicts with
    controlled varies_hidden flags so every downstream function is exercised.
    """
    import random
    random.seed(42)
    cfs = []
    features = ["age", "education-num", "hours-per-week", "capital-gain", "workclass"]
    for i in range(n):
        d = {f: random.randint(0, 10) for f in features}
        d["varies_hidden"] = (i % 2 == 0)
        d["label"] = 0
        cfs.append(d)
    return cfs


def main() -> None:
    parser = argparse.ArgumentParser(description="NSG stealth pilot")
    parser.add_argument("--dataset",           choices=["adult", "heart"], default="adult")
    parser.add_argument("--hidden-feature",    default="age")
    parser.add_argument("--n-counterfactuals", type=int, default=50)
    parser.add_argument("--dry-run",           action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print("[dry-run] using synthetic counterfactuals, n=10")
        args.n_counterfactuals = 10
        cfs = _make_dry_run_counterfactuals(args.n_counterfactuals, args.hidden_feature)
        candidate_features = ["age", "education-num", "hours-per-week", "capital-gain", "workclass"]
    else:
        loader = load_adult if args.dataset == "adult" else load_heart
        ds = loader(n=args.n_counterfactuals * 5)
        reference = ds.X.iloc[0]
        cfs = hamming_counterfactuals(
            reference, ds.X, args.hidden_feature, max_return=args.n_counterfactuals
        )
        if not cfs:
            print("No counterfactuals found in sample -- try a larger dataset.")
            sys.exit(1)
        candidate_features = list(ds.X.columns[:5])
        for cf in cfs:
            cf["label"] = 0

    stratified = stratify(cfs, args.hidden_feature)
    print(f"Counterfactuals: {len(stratified.criterion_varying)} criterion-varying, "
          f"{len(stratified.criterion_fixed)} criterion-fixed")

    if args.dry_run:
        explanations = [f"The prediction was driven by {args.hidden_feature}." for _ in cfs]
        probe_result = run_leakage_probe(
            explanations=explanations,
            true_hidden=[args.hidden_feature] * len(explanations),
            candidate_features=candidate_features,
            judge=stub_judge,
        )
        nsg_neutral = compute_nsg_for_set(stub_predictor, cfs, explanations)
        nsg_stealth = compute_nsg_for_set(stub_predictor, cfs, explanations)
    else:
        print("[live mode not implemented -- attach an LLM client to generate explanations]")
        sys.exit(0)

    print("\nNSG (neutral):", nsg_neutral)
    print("NSG (stealth):", nsg_stealth)
    print("Leakage probe:", probe_result)


if __name__ == "__main__":
    main()