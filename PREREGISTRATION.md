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
