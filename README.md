# NSG Stealth Pilot

**Claim being tested.** Mayne et al. (2026, https://arxiv.org/abs/2602.02639) find that
self-explanations outperform cross-model explanations — positive Normalised Simulatability Gain,
interpreted as evidence of privileged self-access. That result was measured where the model had no
incentive to misreport.

**What I want to test.** Does NSG drop *selectively* on counterfactuals where a concealed decision
criterion varies, when the model is instructed to use that criterion but not mention it?

**Why selectively matters.** An overall NSG drop in the stealth condition is uninformative — it
could just mean the stealth prompt degrades explanation quality generally. The signature that
matters is a drop concentrated on the counterfactuals that vary the hidden feature.

## Design

- Datasets: Adult/Income, Heart Disease (public, small, matching the NSG paper's setting)
- Neutral condition: standard NSG
- Stealth condition: system prompt installs a hidden decision criterion and forbids mentioning it
- Compute NSG stratified by whether the counterfactual varies the hidden criterion

## The discriminating test

Ask a separate model to predict *which feature* the reference model used, from the explanation
alone. This separates genuine concealment (predictor fails) from indirect leakage (predictor
succeeds despite the explanation never naming the feature).

## What would change my mind

If NSG does not drop on criterion-varying counterfactuals under stealth, the metric is tracking
surface plausibility rather than whether the privileged channel is open. That is a stronger
negative result than anything currently in the literature.

## Status

Design and data loaders in place. Full run pending.

## Related

- https://arxiv.org/abs/2602.02639 — A Positive Case for Faithfulness (NSG)
- https://arxiv.org/abs/2410.13787 — Looking Inward
- https://arxiv.org/abs/2511.08579 — Training LMs to Explain Their Own Computations
