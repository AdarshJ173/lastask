# BitCut Phase 1: pre-registered kill test

Written and committed **before** any learner was implemented or run. The
only thing run before this file was the toy world itself, on calibration
seed 999, with no learner (base greedy accuracy about 23%, sampled pass@1
about 18%, lookup control at 12.5% chance).

## Claim under test

"BitCut" = a Bayesian particle posterior over a tiny adapter subspace,
updated by exact Bayes from single binary verifier checks, choosing each
check by BALD (expected information gain), with no backpropagation. The
claim: when verifier calls are the scarce resource, this reaches a target
accuracy with far fewer calls than policy-gradient or evolution-strategy
post-training on the same subspace, and the active choice of checks is a
real part of that gain.

## Toy world (bitcut/env.py)

- 8 answers per prompt, prompts are 32-dim Gaussian vectors.
- Frozen base model with weak latent skill on the true rule plus a fixed
  bias direction outside the adapter basis.
- A verifier call checks one (prompt, answer) pair and returns 1 or 0.
- `K` = intrinsic dimension of the rule. Subspace learners get exactly the
  K-dim basis that contains the rule (equally generous to all of them).
  Full learners adapt all F = 128 feature weights.
- Rule kinds: `compressible` (K in 4, 8, 16, 32), `lookup` (random label
  per prompt, K = 8 basis; nothing can generalise), `misspecified` (K = 16,
  30% of the rule's norm outside the basis; exploratory, no criterion).
- Learners query a pool of 4,096 training prompts. Metrics use 2,000 fresh
  held-out prompts.

## Stage 0 (placebo stripping)

The primary metric is **greedy** held-out accuracy. Greedy decoding is the
limit of zero-bit sharpening (entropy minimisation), so no learner gets
credit for sharpening. Elicitation gain = base greedy minus base sampled
accuracy is reported for every world.

## Learners

| Name | What it is |
|---|---|
| `bitcut` | M = 256 particles, prior N(0, 3^2 I) on the K-dim adapter, likelihood P(y=1 given x, a, theta) = 0.02 + 0.96 softmax(base + adapter)[a], BALD over 128 random pool prompts x 8 answers per step, resample when ESS < M/2 followed by 3 adaptive random-walk Metropolis-Hastings moves on the full data likelihood. Deploys the posterior-mean adapter. Stops when the best query is worth < 0.01 bits (a Bayesian stop receipt, not a proof). |
| `passive` | Identical posterior and deployment, but each check is a random pool prompt with an answer sampled from the current posterior-mean policy. Isolates the value of choosing checks. |
| `grpo_sub` | GRPO on the K-dim adapter: groups of G sampled answers per prompt, 2 prompts per step, group-normalised advantages, Adam. Each sampled answer checked = 1 call. |
| `grpo_full` | Same, on all 128 feature weights. |
| `es_sub` | Antithetic evolution strategies on the K-dim adapter, 4 pairs per step, each perturbed adapter scored on 4 prompts with its greedy answer (32 calls per step), Adam. |
| `placebo` | `grpo_sub` with its tuned settings, rewards shuffled across the batch, so checks carry no information about correctness. |

Baselines are tuned, BitCut is not: on tuning seeds 100 and 101 only, per
K, pick from these grids by fewest calls to 90% (ties: highest mean greedy
accuracy over checkpoints).

- `grpo_sub`, `grpo_full`: lr in {0.01, 0.03, 0.1, 0.3}, G in {4, 8}.
- `es_sub`: sigma in {0.3, 1.0}, lr in {0.03, 0.1, 0.3}.

BitCut and passive settings above are fixed now and not changed after
seeing results. If a bug is found, the fix and its effect will be logged
in RESULTS.md, not hidden.

## Budget and measurements

- Budget: 4,096 verifier calls. Checkpoints at 16 x sqrt(2)^j up to 4,096.
- Test seeds 0 to 4 (5 seeds) per world.
- Calls-to-90% = first checkpoint with held-out greedy accuracy >= 0.90,
  else "not reached" (counted as > 4,096).
- Bit ledger per check = H(q), q = the learner's own predicted probability
  that the checked pair is correct (policy probability for GRPO and ES,
  posterior predictive for BitCut and passive). An upper bound on what that
  check could tell that learner.
- Amplification = mean held-out log2-likelihood gain per prompt divided by
  mean bits per check. Above 1 means each bit paid in predicts more than one
  bit about a fresh prompt.
- Forward-pass compute is logged too. BitCut spends far more of it per
  call; the test is only about verifier calls.

## Kill criteria (median over the 5 test seeds)

- **P1, main claim.** For every compressible K >= 8: BitCut's calls-to-90%
  is at most 1/3 of `grpo_sub`'s and at most 1/2 of `es_sub`'s. When a
  baseline never reaches 90%, 4,096 is used as a lower bound for it and the
  criterion passes only if 4,096 / BitCut's calls clears the ratio.
  **If P1 fails, the algorithmic claim is dead.**
- **P2, active choice.** For every compressible K >= 8: BitCut's
  calls-to-90% is at most 1/1.5 of `passive`'s. If P1 passes but P2 fails,
  the gain comes from Bayesian inference in a small subspace, not from
  "bit-cutting", and the claim is narrowed to that.
- **P3, controls.** On `lookup`, every learner's held-out greedy accuracy
  at 4,096 calls stays below 15.5% (chance + 3 points), and `placebo` never
  beats the base model by more than 3 points on any world. If this fails
  the harness is broken and no other result counts.
- **P4, amplification.** On compressible K >= 8, BitCut's amplification at
  its calls-to-90% checkpoint is above 1. Reported for all learners.

Known limits stated in advance: the subspace learners are handed the right
basis; the likelihood family matches the world closely; the "base model"
is linear, not a transformer. Passing Phase 1 only earns a Phase 2 test on
a real small language model; it proves nothing about LLM post-training.

---

# Phase 1b: pre-registered re-test (written after Phase 1, before running 1b)

Phase 1 failed as written (see RESULTS.md). Post hoc exploration (E1)
suggested the K=32 failure was particle collapse. This re-test fixes the
settings now and runs them on **new test seeds 10 to 14**, which no
learner has ever seen.

Changes from Phase 1, and only these:

- `bitcut` and `passive`: 1,024 particles and 10 MH moves per
  resampling. Everything else unchanged (prior, likelihood, 128 candidate
  prompts, stop at 0.01 bits, posterior-mean deployment).
- Budget: 2,048 calls for `bitcut` and `passive` (CPU time grows with the
  data; in E1 every seed reached 90% by 362 calls). Baselines keep 4,096.
  A Bayesian learner that has not reached 90% by 2,048 counts as not
  reached.
- Baselines reuse the Phase 1 tuned settings (`results/tuned.json`);
  the wider grid in E2 did not beat them.
- P3 is rewritten because "never" over hundreds of checkpoints tests the
  tail of a random walk, not information leakage: on `lookup`, every
  learner's end accuracy on every seed is below 15.5%; and for each world,
  the placebo's **median** change over the base model at its final
  checkpoint is at most +3 points.

P1, P2 and P4 are unchanged. Results go in `results/runs_1b.csv` and
RESULTS.md whatever they show.

---

# Phase 2: real language model (pre-registered before any GPU run)

Written and committed before the GPU job was started, so before any Phase 2
answer was sampled, any feature computed or any learner run. Phase 1 and 1b
settings are not changed here.

## Question

Does the Phase 1b result (Bayesian inference in a tiny adapter subspace needs
far fewer verifier calls than GRPO or ES) survive contact with a real model,
real answers and a real verifier?

## Setup (phase2/gpu.py, bitcut/realworld.py)

- Model: Qwen2.5-0.5B-Instruct, bf16, system prompt asking for a boxed final
  answer. Task: GSM8K (MIT licence). Verifier: the last boxed number (else
  the last number) equals the reference answer.
- Prompts: 4,608 GSM8K train questions (shuffled with seed 0): the first
  4,096 are the query pool, the next 512 are a validation split used only
  for baseline tuning. All 1,319 GSM8K test questions are the held-out set.
  GSM8K is used instead of Countdown because a 0.5B model solves almost no
  Countdown problems, which would leave nothing to learn.
- Each prompt gets 8 answers sampled from the base model at temperature 1,
  top-p 1, top-k off, no repetition penalty, up to 400 new tokens.
- Adapter: theta in R^K added to every decoder layer's MLP down-projection
  as sum_k theta_k (x . v_k) u_k with fixed random unit vectors (seed 1234).
  K in {8, 32} are the first 8 and 32 of 64 directions.
- Features: g(x, a) = gradient at theta = 0 of the answer's mean per-token
  log-prob. Base score = the mean per-token log-prob. Both are rescaled on
  the pool without labels (bitcut/realworld.py). A learner's policy picks
  among the 8 sampled answers with softmax(base + <theta, g>). This is the
  first-order picture of the adapted model restricted to those 8 answers.
- A verifier call reveals whether one (prompt, answer) pair is correct.

## Metric

- Pick accuracy: on the 1,319 test prompts, is the answer the policy ranks
  first among its 8 correct? (Stage 0 placebo stripping, as in Phase 1.)
- Base = pick accuracy at theta = 0. Oracle = pick accuracy of the MAP adapter
  fitted on all 32,768 pool labels (same likelihood and prior as BitCut).
- Target = base + half the oracle gain. Calls-to-target = first checkpoint
  (16 x sqrt(2)^j) at or above it.

## Learners

Identical code to Phase 1b. bitcut and passive: M = 1,024, 10 MH moves,
budget 2,048 calls. grpo_sub and es_sub: budget 4,096 calls, grids as in
Phase 1, tuned per K on seeds 100 and 101 against the validation split.
placebo = tuned grpo_sub with shuffled rewards. Test learner seeds 0 to 4.
grpo_full has no counterpart here (there is no full-feature space) and is
dropped.

## Criteria (median over the 5 seeds, per K)

- Gate: oracle minus base pick accuracy >= 2 points. If the gate fails at a
  K, P1 and P2 are "no signal to learn" at that K, not a pass or fail.
- P1: the better of tuned grpo_sub and es_sub needs >= 5x BitCut's calls to
  target (not reached counts as 4,096, so the ratio is a lower bound).
- P2: passive needs >= 1.5x BitCut's calls to target.
- P3: placebo's median change in pick accuracy at its final checkpoint is
  at most +0.5 points.
- P4: BitCut's median amplification at its final checkpoint is above 1.

## Transfer test T (secondary)

The final BitCut posterior mean at K = 32, seed 0, mapped to model units, is
loaded into the real model and GSM8K test accuracy is measured with ordinary
greedy decoding (no sampling, no re-ranking). Pass: higher than the base
model's greedy accuracy at alpha = 1, one-sided exact McNemar p < 0.05.
alpha = 0.5 and 2 and the oracle adapter are reported too, without a
criterion. This checks whether the first-order picture carries over to the
model's own generations; P1 to P4 do not depend on it.

## Honest limits stated up front

- The 8 answers per prompt are fixed after sampling, so learners re-rank a
  fixed set instead of generating new answers. GRPO here is GRPO on that
  fixed set, not full online GRPO on the model.
- Verifier labels are computed once and looked up; a "call" is counting a
  label a real verifier would have produced.
- One basis seed and one model. A different model or task could differ.

---

# Phase 3: adapter directions built from labelled data (pre-registered)

Written and committed on 2026-12-16 before any Phase 3 GPU step or learner
runs. Phase 2 failed its signal gate: a random first-order slice of the
MLP down-projections held no correctness signal. Phase 3 changes one
thing, the basis, and re-runs the same gate and, only if it passes, the
same learners and criteria.

## What changes (phase2/gpu.py `dirs`, `feats` with BASIS=data)

- Direction split: the 512 validation prompts (train rows 4,096 to 4,607)
  and their 8 sampled answers each. No pool or test label is used to build
  the basis.
- For each decoder layer l, accumulate the contrast gradient
  D_l = sum over validation prompts with at least one correct and one wrong
  answer of [mean over correct answers of grad_W meanlogp(a | x) minus mean
  over wrong answers of grad_W meanlogp(a | x)], where W is that layer's
  MLP down-projection weight.
- Take the top 64 singular triplets (s_lk, u_lk, v_lk) of each D_l.
  Direction k is the same rank-one component k in every layer, weighted by
  s_lk / max_l s_l1. The adapter is
  down_proj_l(x) += sum_k theta_k (s_lk / max_l s_l1) (x . v_lk) u_lk,
  with theta shared by all layers, exactly the Phase 2 form with a new
  basis. K in {8, 32} are the first 8 and 32 directions.
- The samples are regenerated with the Phase 2 settings (seed 0, T = 1,
  8 per prompt, 400 new tokens), so base numbers are recomputed, not copied.
- The validation split is still used to tune the baselines, now in a basis
  fitted to its labels. This can only flatter the tuned baselines' choices,
  not BitCut, which is not tuned.

## Order of operations and stop rule

1. `gen`, `dirs`, `feats`, then `bitcut.phase2_run oracle` (the signal
   gate). If the gate fails at both K, stop there: no learners and no
   transfer test are run, and the result is "no signal in the data-built
   basis". This keeps the GPU spend to what the gate needs.
2. If the gate passes at either K, run `tune`, `main`, `report` and the
   transfer test exactly as in Phase 2. P1 and P2 are scored only at a K
   whose gate passed.

## Criteria

Unchanged from Phase 2: gate (oracle minus base pick accuracy >= 2 points
on the 1,319 test prompts), P1 (>= 5x vs the better tuned baseline), P2
(>= 1.5x vs passive), P3 (placebo median change <= +0.5 points), P4
(BitCut amplification > 1), T (BitCut K = 32 seed 0 posterior mean in the
weights beats base greedy accuracy, one-sided exact McNemar p < 0.05).

Reported without a criterion: the in-sample pool gate and within-prompt
AUC (as in phase2/diagnose.py), and, if T runs, the BitCut adapter
rescaled to the all-label adapter's norm (a norm-guard diagnostic; it uses
pool labels, so it is not a learner).

## Honest limits stated up front

- The basis is first-order: features are gradients at theta = 0, so even a
  passing gate measures re-ranking of fixed samples, not generation.
- 512 prompts is a small direction split; a fail could mean too little data
  for directions rather than no signal anywhere.
- One model, one task, one seed for sampling.

# Phase 4: active choice measured at fine resolution (written before running)

Written 2026-12-16 after Phase 1b and after an exploratory look on seeds
300 to 302 (`bitcut/explore4.py`, `results/explore4.csv`). The Phase 1b P2
verdict stays FAIL as written; this phase does not change it.

## Why

Phase 1b measured calls to 90% only at checkpoints spaced by a factor of
sqrt(2) (16, 23, 32, 45, 64, 91, 128, 181, 256, 362, ...). On that grid a
ratio between two learners can only come out as 1, 1.41, 2, 2.83 and so on,
so any true ratio from 1.42 to 1.99 can read as 1.41. Every Phase 1b
per-seed value sits on a grid point (results/runs_1b.csv). The exploratory
seeds also tried two ways to make the active choice itself better, EPIG
(expected information about which answer is right on 64 unlabelled pool
prompts) and 1,024 candidate prompts instead of the default; neither
reached 90% in fewer median calls than plain BALD at any K
(results/explore4.csv). So Phase 4 keeps BitCut exactly as in Phase 1b and
asks the P2 question again with a finer ruler.

## Setup (bitcut/run.py `phase4`)

- Worlds: compressible K in {8, 16, 32}, as in P2.
- Seeds: 20, 21, 22, 23, 24 (new; never run before).
- Learners: bitcut and passive, M = 1,024, 10 MH moves, BALD, identical
  code and settings to Phase 1b; budget 768 calls.
- Checkpoints: every 4 calls from 16 to 768. Calls to 90% is the first
  checkpoint whose held-out greedy accuracy is at least 0.90, as before.

## Criterion

P2 (unchanged wording): median over the 5 seeds of passive calls to 90%
divided by median BitCut calls to 90% is at least 1.5 at every K. A seed
that never reaches 90% counts as 4,096 for passive and as a fail for
BitCut, as in `bitcut/report.py`. Pass or fail is reported either way.

## Honest limits stated up front

- A finer ruler can also lower a ratio; Phase 1b's 2.02x at K = 8 could
  shrink.
- This is still the toy world. A pass here says active choice beats random
  choice by 1.5x when measured properly, not that it does on a real model.
