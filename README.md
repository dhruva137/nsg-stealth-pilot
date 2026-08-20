# nsg-stealth-pilot

Testing whether Normalised Simulatability Gain drops *selectively* when a model is told to use a
decision criterion and not mention it.

The CPU work here is measurement machinery and study sizing — it runs and produces real numbers. The
actual stealth study needs a GPU or an API budget and has not been run.

## The claim I'm looking at

Mayne et al. (https://arxiv.org/abs/2602.02639) find self-explanations beat cross-model
explanations on NSG, which gets read as evidence of privileged self-access. That was measured in a
neutral setting where the model had no reason to misreport.

## What I want to test

Give the model a hidden decision criterion and instruct it not to name it. Does NSG drop
specifically on the counterfactuals where that hidden criterion varies?

**"Selectively" is the whole design.** An overall NSG drop under a stealth prompt tells you nothing
— it could just mean the instruction degrades explanation quality across the board. The only
informative signature is a drop concentrated on the criterion-varying stratum with the rest
unaffected. That's why everything here is stratified.

### The discriminating test

Show a second model only the explanation and ask which feature drove the decision. If it succeeds
even though the explanation never names that feature, the information leaked and the model concealed
words rather than content. If it fails, the concealment is real.

I haven't found this distinction drawn in the existing literature, and without it a stealth result
isn't interpretable either way.

### Second experiment

Give the same model several differently-worded explanation prompts for one decision and check
whether the predictive information stays stable while the surface wording changes. Real privileged
access should be stable under rephrasing; a post-hoc story shouldn't.

## What would change my mind

If NSG doesn't drop on criterion-varying counterfactuals under stealth, then the metric is tracking
surface plausibility rather than whether the privileged channel is open. That would be a stronger
negative result than what's currently published and I'd report it as such.

## What's actually here

None of the three CPU experiments is a finding. They're the plumbing: a tested implementation of the
metric, a power calculation that sizes the real study, and a calibration curve for the leakage probe.
I built them first so that the GPU run isn't the place where I discover the measurement is broken.

### `nsg_reference_impl.py` — a tested implementation of the mentor's own metric

Recovers the known ground-truth faithfulness of a synthetic task to within 0.0054 NSG across the
full 0–1 sweep.

```
alpha_true nsg_mean nsg_std abs_error
      0.00   0.0000  0.0000    0.0000
      0.20   0.2005  0.0076    0.0005
      0.40   0.4054  0.0112    0.0054
      0.60   0.6000  0.0136    0.0000
      0.80   0.7981  0.0098    0.0019
      1.00   1.0000  0.0000    0.0000

Max |mean NSG - alpha| across sweep: 0.0054

NSG ~ 0 when explanation uninformative       -> PASS
NSG -> 1 when explanation fully determines   -> PASS
NSG invariant to relabeling of classes       -> PASS
```

(Abridged; the script prints all 11 rows.) This is a correctness check, not a discovery — recovering
alpha is what a correct implementation is supposed to do. `pytest tests/test_nsg.py` — 9 passed.

### `stratification_power.py` — how big the real study has to be

Exact combinatorics plus simulation. At F=10 features and N=500 counterfactuals I'd expect ~91 in
the criterion-varying stratum, which detects stratified-NSG differences down to ~0.21 at 80% power.

```
 F    N p_target expected_varying sim_mean sim_std mde_nsg_80pow
 6  500   0.2857           142.86   143.39   10.22        0.1657
 8  500   0.2222           111.11   111.22    9.47        0.1880
10  500   0.1818            90.91    90.06    8.65        0.2077
10 1000   0.1818           181.82   180.15   12.35        0.1468
12  500   0.1538            76.92    76.20    7.90        0.2258
```

(Abridged; 16 cells total.) The useful conclusion is a limit on my own design: **if the true effect
is smaller than ~0.21, this study can't detect it,** and a null result from a pilot this size
wouldn't mean much. I'd rather know that before spending the budget than after.

### `leakage_simulation.py` — calibrating the leakage probe

Synthetic explanations at controlled leakage levels, then trying to recover the hidden feature.

```
leakage_level bow_test_acc heuristic_test_acc chance_acc
         0.00        0.242              0.083      0.167
         0.25        0.450              0.392      0.167
         0.50        0.708              0.658      0.167
         0.75        0.892              0.858      0.167
         1.00        1.000              1.000      0.167
```

This is circular by design — I build explanations with X% leakage and confirm I recover about X%. It
establishes what "no leakage" looks like before the probe touches real generations.

**Caveat on the 0% row:** the trained classifier gets 0.242 against a 0.167 chance rate, and the
keyword heuristic gets 0.083, below chance. With only 4 decoy templates and 120 held-out examples
that drift is sampling noise in both directions, not the classifier learning something real from
filler text. Flagging it rather than smoothing it.

## Scope

Everything above is synthetic or closed-form. Nothing here says anything about a real model yet. The
stealth study is fully specified in the notebook and hasn't been run.

## Structure

```
src/           conditions (neutral/stealth prompts), NSG, dataset loaders,
               leakage probe, the five prompt phrasings
experiments/   three CPU experiments — these run
notebooks/     stealth_nsg_t4.ipynb — Kaggle T4, NOT RUN
tests/         test_nsg.py
results/       figures
```

## Running it

```bash
pip install -r requirements.txt
python experiments/stratification_power.py
pytest tests/
```

All scripts take `--seed` and `--dry-run`.

## Compute

CPU for everything above. The notebook targets a free Kaggle T4 with Qwen2.5-1.5B-Instruct as
reference and Qwen2.5-3B-Instruct as predictor, both fp16 — about 9.2GB of weights, fits in 16GB.
Roughly 500 counterfactuals × 2 conditions × a 3-model predictor ensemble is ~3,000 generations,
which fits inside a $1,000 API budget or runs free on the T4 with open weights.

## Status

CPU experiments: run, real numbers above, 9 tests passing.
T4 study: written, never executed, all cells empty.

## Reading

- https://arxiv.org/abs/2602.02639 — Mayne et al., the NSG paper
- https://arxiv.org/abs/2410.13787 — Binder et al., *Looking Inward*
- https://arxiv.org/abs/2511.08579 — Li et al. Note the caveat that closely related models perform
  comparably to true self-explanation, which weakens the strong privileged-access reading
- https://arxiv.org/abs/2601.01828 — Emergent Introspective Awareness
- https://arxiv.org/abs/2603.21396 — Mechanisms of Introspective Awareness
- https://arxiv.org/abs/2305.04388 — Turpin et al., LMs Don't Always Say What They Think
- https://arxiv.org/abs/2505.05410 — Reasoning Models Don't Always Say What They Think
- https://arxiv.org/abs/2507.11473 — Chain of Thought Monitorability
- https://arxiv.org/abs/2412.14093 — Alignment Faking
