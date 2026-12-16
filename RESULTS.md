# BitCut results

## Phase 3: a basis built from labelled data (Qwen2.5-0.5B-Instruct on GSM8K), pre-registered

**Verdict: FAIL at the signal gate, so the run stopped there, as written
in advance.** Phase 2 failed because a random slice of the model held no
signal about which answer was right. Phase 3 changed only that one thing:
the adapter directions were built from labelled answers on 512 validation
prompts (the contrast gradient between right and wrong answers, then the
top singular directions of each layer's MLP down-projection). The rules
are in [PREREGISTRATION.md](PREREGISTRATION.md), committed before the GPU
run; the outputs are in [results/phase3/](results/phase3/).

| Signal gate (1,319 test prompts, needs >= +2 points) | K = 8 | K = 32 |
|---|---|---|
| Pick among 8 by base log-prob (no adapter) | 47.9% | 47.9% |
| Pick with an adapter fit on **all** pool labels | 47.1% | 47.3% |
| Change | -0.8 points | -0.6 points |
| Gate | FAIL | FAIL |

No learner and no transfer test ran, so P1 to P4 and T were not scored.
The pre-registered reading is "no signal in the data-built basis".

What the numbers say, reported without a criterion
([results/phase3/report.txt](results/phase3/report.txt),
[diagnose.json](results/phase3/diagnose.json)):

- On the 512 validation prompts that built the directions, the K = 32
  adapter scores 63.5% against 59.4% for the base (+4.1 points). On held-out
  test it scores 47.3% against 47.9%. The basis fits the split that made it
  and does not carry over.
- Even in-sample, on the pool it was fitted to, the all-label adapter does
  not beat the base pick (62.2%): 61.9% at K = 8, 62.1% at K = 32, 61.9% to
  62.3% at K = 64.
- Telling right from wrong answers within a prompt (AUC) stays at the base
  model's 0.649 (0.645 to 0.647 with the adapter).

What it teaches: a first-order adapter on the MLP down-projections, shared
across layers and fitted to re-rank fixed samples, does not separate right
from wrong GSM8K answers for this model, whether its directions are random
(Phase 2) or built from labels (Phase 3). 512 direction prompts is a small
split, so this does not rule out every data-built basis. It does rule out
the cheapest one, and it means BitCut's toy-world wins (Phases 1b and 4)
have still not been shown on a real model. Cost: one RTX 4090 for 56
minutes, about $0.32.

## Phase 2: a real model (Qwen2.5-0.5B-Instruct on GSM8K), pre-registered

**Verdict: the signal gate fails, so P1 and P2 are "no signal to learn";
P3 passes; P4 fails; the transfer test T fails badly.** This is a
negative result, kept here in full. Design and thresholds:
`PREREGISTRATION.md` (Phase 2 section). Raw outputs: `results/phase2/`.

### Set-up in one paragraph

For 5,927 GSM8K problems (4,608 train-split prompts: a 4,096-prompt
query pool and 512 for validation; plus all 1,319 test problems) the base model sampled 8 answers at temperature 1
(47,416 answers, mean 295 tokens). A K-dimensional adapter lives on the
MLP down-projections, spanned by a fixed random basis (seed 1234). Each
answer gets a feature vector: the gradient of its mean log-probability
along that basis. A learner sees only these features and buys correctness
labels ("verifier calls"); it is scored by **pick accuracy**: re-rank each
test prompt's 8 answers by the adapted log-probability and check whether
the top one is correct. Run on one RTX 4090 (RunPod community, $0.34/h).

### The ceiling: there was nothing to learn in this subspace

| Quantity (GSM8K test, 1,319 problems) | Accuracy |
|---|---|
| One sampled answer at T = 1 | 35.5% |
| Greedy decoding, base model | 46.2% (610/1,319) |
| Pick among 8 by base log-prob (no adapter) | 47.9% |
| Pick, adapter fit on **all** 32,768 labels, K = 8 | 47.8% |
| Pick, adapter fit on all labels, K = 32 | 47.3% |
| At least one of the 8 answers is correct | 71.3% |

The pre-registered gate needed the all-label adapter to beat the base
pick by at least 2 points. It loses by 0.1 to 0.6 points at both K, so
**no learner could pass P1 or P2 here, and none is claimed.**

Post-hoc check (`phase2/diagnose.py`, **not pre-registered**): even
in-sample on the pool, the all-label adapter does not beat the base pick
(62.2% vs 61.9% to 62.3%, for K = 8, 32, 64 and prior scale 3 or 30), and
within-prompt AUC barely moves (0.649 vs 0.649 to 0.650). A random
first-order subspace of the down-projections carries essentially no
correctness signal beyond the base log-probability.

### What the learners did (median of 5 seeds, `results/phase2/report.txt`)

| Final test pick accuracy | K = 8 | K = 32 |
|---|---|---|
| Base pick (no adapter) | 47.9% | 47.9% |
| BitCut (active Bayes) | 41.4% (stopped at 347 calls) | 37.2% (stopped at 1,715 calls) |
| Passive Bayes | 44.7% | 43.7% |
| GRPO, subspace, tuned | 44.5% | 44.4% |
| ES, subspace, tuned | 45.6% | 42.7% |
| Shuffled-reward placebo | 42.5% | 43.1% |

Every learner ends **below** the base model. On a problem with no signal,
every update is fitting noise.

- **P3 (placebo learns nothing): PASS.** The placebo's median change is
  -5.5 points (K = 8) and -4.8 points (K = 32), under the +0.5 threshold.
- **P4 (amplification > 1): FAIL.** BitCut's amplification is -0.76
  (K = 8) and -3.80 (K = 32): it made the model worse.
- Bayesian learners start far below the base (about 36% after 16
  labels): with few labels the posterior mean is a random direction.

### Transfer test T: the adapter inside the real model (`transfer.json`)

The K = 32 BitCut posterior mean (seed 0) and the all-label adapter were
written into the model's weights and decoded greedily on all 1,319 test
problems, scored against the base with a one-sided exact McNemar test.

| Adapter | Greedy accuracy | Gained / lost vs base | p |
|---|---|---|---|
| None (base) | 46.2% | | |
| All-label adapter (norm 6) | 35.6% | +93 / -233 | 1.0 |
| BitCut, scale 0.5 (norm 69) | 2.2% | +14 / -595 | 1.0 |
| BitCut, scale 1 (norm 138) | 1.5% | +12 / -602 | 1.0 |
| BitCut, scale 2 (norm 277) | 1.3% | +9 / -602 | 1.0 |

**T fails.** In model units the BitCut posterior mean is about 23 times
larger than the all-label adapter, and it breaks generation. Even the
all-label adapter, which only re-ranks answers on the pool, costs 10.6
points of greedy accuracy: a re-ranking signal is not a decoding signal.

### What Phase 2 teaches

1. **The bottleneck moved.** Phase 1 asked whether a Bayesian learner
   could find the right point in a subspace quickly. Phase 2 shows the
   harder question comes first: finding a subspace that carries signal at
   all. A random first-order basis of 8 to 64 directions did not.
   Candidates were bases from gradient PCA on labelled answers, learned
   low-rank bases, or features from the model's own hidden states. Phase 3
   (above) tried the first and its gate failed too.
2. **BitCut has a failure mode we did not foresee.** When nothing in the
   features predicts the label (bits per call stayed near 0.9 of a coin
   flip), the posterior mean drifts to a large norm, and the stop rule
   still fires. A norm guard or shrinkage toward zero, plus a check that
   the oracle beats the base before trusting any adapter, belong in the
   method.
3. **The Phase 1b claim stands only for the toy world** where the
   subspace is known to contain the answer.

### Reproduce

On a GPU (versions in `phase2/requirements-gpu.txt`, about an hour on
an RTX 4090): `python phase2/gpu.py gen` then `python phase2/gpu.py feats`,
which writes `results/phase2/feats.npz` (about 12 MB). On CPU:
`python -m bitcut.phase2_run oracle`, `tune`, `main` and `report`. For
the transfer test: `python phase2/make_theta.py`, then on the GPU
`python phase2/gpu.py evalt results/phase2/theta_evalt.json`. Finally
`python phase2/summarize.py` writes the committed summaries.
`feats.npz` and the full per-checkpoint `runs.csv` are regenerated, not
committed. Committed here: the aggregated curves (`curves.csv`), each
run's final numbers (`final.csv`), the report, the transfer test, the
post-hoc diagnostics and the exact environment.

---

# BitCut Phase 1 results (CPU, toy world)

## Latest: Phase 4, the active-choice question measured properly (pre-registered, new seeds 20 to 24)

**P2 PASS.** Choosing each verifier check by expected information (BALD)
reaches 90% held-out accuracy in about half the calls that random checks
need with the same Bayesian posterior: **2.11x at K=8, 1.94x at K=16 and
1.97x at K=32** (needed 1.5x at every K). Raw numbers:
`results/runs_4.csv`, `results/report_4.txt`. Design written before the
run: `PREREGISTRATION.md`, Phase 4.

| World | BitCut calls to 90% (5 seeds) | Passive calls to 90% (5 seeds) | Ratio of medians |
|---|---|---|---|
| K=8 | 36, 36, 28, 44, 44 (median 36) | 52, 100, 92, 52, 76 (median 76) | 2.11x |
| K=16 | 72, 60, 64, 64, 68 (median 64) | 140, 100, 124, 152, 92 (median 124) | 1.94x |
| K=32 | 140, 144, 148, 140, 128 (median 140) | 300, 192, 316, 276, 272 (median 276) | 1.97x |

Why Phase 1b read 1.4x: it scored progress only at checkpoints a factor
of sqrt(2) apart, so a ratio could only come out as 1.41x, 2x, 2.83x and
so on. Phase 4 changed nothing about BitCut or the passive learner; it
used fresh seeds and checked every 4 calls. Two attempts to improve the
choice itself (EPIG on unlabelled prompts, and 1,024 candidate prompts)
did not help on the exploratory seeds 300 to 302
(`results/explore4.csv`), so they are not used. **Phase 1b's P2 FAIL stays
recorded below as it was.** Together, Phases 1b and 4 mean that on the toy
world all four pre-registered claims have now passed on fresh seeds:
Bayesian inference in a tiny subspace gives the 23x to 91x saving over
GRPO and ES, and active choice adds about 2x on top.

## Phase 1b re-test (pre-registered, new seeds 10 to 14)

**P1 PASS, P3 PASS, P4 PASS, P2 FAIL.** With 1,024 particles, BitCut
reaches 90% held-out accuracy at every K on every seed. Raw numbers:
`results/runs_1b.csv`, `results/report_1b.txt`.

| Rule | BitCut | Passive Bayes | GRPO (subspace) | GRPO (full) | ES (subspace) |
|---|---|---|---|---|---|
| K=4 | 32 | 64 | 1,456 | not reached | 2,912 |
| K=8 | 45 | 91 | 4,096 | not reached | not reached |
| K=16 | 91 | 128 | not reached | not reached | not reached |
| K=32 | 181 | 256 | not reached | not reached | not reached |

- P1: 91x, 45x and 23x fewer calls than tuned GRPO and ES at K = 8, 16, 32
  (lower bounds where they never got there in 4,096 calls).
- P2 fails: choosing checks by expected information beat random checks
  with the same posterior by 2.0x at K=8 but only 1.4x at K=16 and 32
  (needed 1.5x). As pre-registered, **the claim narrows**: the big gain is
  Bayesian inference over a tiny adapter subspace; active "bit-cutting" is
  a real but modest extra (1.4x to 2x), not the engine.
- P3: lookup stays at chance for every learner; the placebo's median end
  change is at most -0.4 points in every world (its single-checkpoint
  maximum was still +32.7, the random-walk tail).
- P4: amplification 2.6 to 2.8 at the 90% point for every seed and K.
- Same caveats as below: the subspace learners get the exact basis, the
  likelihood family matches the world, and BitCut spends tens of
  thousands of times more forward compute.

The rest of this file is the original Phase 1 run (seeds 0 to 4), which
failed as written and led to the 1b fix.

**Verdict: the pre-registered test fails as written (all four criteria).**
The reasons are specific, and two of them point at a real effect, so read
past the verdict. Raw numbers: `results/runs.csv`, scored by
`python -m bitcut.report` into `results/report.txt`.

## What was pre-registered and what happened

Median verifier calls to reach 90% held-out greedy accuracy, 5 test seeds,
4,096-call budget ("not reached" = fewer than 3 of 5 seeds got there).

| Rule | BitCut | Passive Bayes | GRPO (subspace, tuned) | GRPO (full) | ES (subspace, tuned) |
|---|---|---|---|---|---|
| K=4 | 23 | 64 | 1,456 | not reached | 2,048 |
| K=8 | 45 | 128 | not reached | not reached | not reached |
| K=16 | 128 | 256 | not reached | not reached | not reached |
| K=32 | **not reached (stalls ~60%)** | not reached | not reached | not reached | not reached |

| Criterion | Result | Why |
|---|---|---|
| P1: at every K >= 8, >= 3x fewer calls than GRPO and >= 2x fewer than ES | FAIL | Passes hugely at K=8 (91x lower bound) and K=16 (32x), fails at K=32 |
| P2: >= 1.5x fewer calls than passive Bayes | FAIL | 2.84x at K=8, 2.00x at K=16, fails at K=32 |
| P3: lookup stays at chance, placebo never gains > 3 points | FAIL | Lookup is at chance for all learners (best 14.7%). The placebo's mean change is -6.3 points, but a zero-information random walk drifted up by up to +48 points on a few low-K seeds. I wrote "never" (a max over 510 checkpoints) where a median belonged |
| P4: amplification > 1 at BitCut's 90% point | FAIL | 2.5 to 2.8 at K=8 and 16, undefined at K=32 |

**K=32 failure is particle collapse**, the failure mode named in advance:
with 256 particles and 3 MH moves the cloud agrees with itself too early,
the stop rule fires (no check looks worth 0.01 bits), and accuracy sits
near 60%. The stop rule is a Bayesian receipt, not a proof, and here it
was confidently wrong.

## Exploratory follow-ups (post hoc, do not count)

- **E1, more particles** (`results/explore_particles.csv`): 1,024
  particles and 10 MH moves. Every seed reaches 90%. Median calls:
  K=8 45 (passive 128), K=16 91 (passive 128), K=32 181 (passive 362).
  Under the original criteria this would pass P1 everywhere, pass P2 at
  K=8 and 32, and miss P2 at K=16 (1.4x).
- **E2, wider baseline grid** (`results/explore_grid.csv`): learning rate
  up to 3, bigger batches and populations. Best settings stayed at lr 0.3;
  ES now reaches 90% at K=8 in a median 2,912 calls, GRPO still does not,
  and neither reaches it at K=16 or 32. The pre-registered grid was not
  cheating the baselines.

## What this actually shows

1. **Most of the gain is Bayesian inference in a small subspace, not
   "bit-cutting".** Passive Bayes (random checks, same posterior) is
   already 10x to 30x better than tuned GRPO and ES. Choosing checks by
   expected information adds a further 1.4x to 2.8x.
2. **It costs forward compute.** At K=16 BitCut used tens of thousands of
   times more forward work than GRPO in this toy (rough count). On a real LLM each particle
   is a forward pass, so this only pays when verifier calls (people, slow
   provers, robots) cost far more than GPU time.
3. **The toy is generous.** Subspace learners are handed the exact basis
   that contains the rule, and the likelihood family matches the world.
   In the misspecified world (30% of the rule outside the basis) every
   learner tops out near 75%, BitCut included.
4. **Shuffled-reward placebos are not zero-risk controls.** With Adam at
   a high learning rate they random-walk, and in 4 to 8 dimensions a random
   walk sometimes lands near the rule. This is a small, clean
   demonstration of how "random reward helped" results can appear.

## What it would take to count

Pre-register Phase 1b before running it: 1,024 particles, 10 MH moves,
P3 rewritten as "placebo's median change <= +3 points", same seeds
policy with new test seeds 10 to 14. Then Phase 2 on a real small model
(Qwen2.5-0.5B, d = 16 to 32 adapter basis, Countdown), where the open
question is whether a good low-dimensional basis exists at all.
