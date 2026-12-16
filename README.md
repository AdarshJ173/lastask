# LastAsk & BitCut: how little feedback does a model need?

**In one line:** LastAsk proves when more yes-or-no feedback can no longer
change a decision (it asks 2.81 of 16 questions on MovieLens 1M with no
answer ever changed), and BitCut learns from single verifier checks with
23× to 91× fewer calls than tuned GRPO on a pre-registered toy world, with
smart question choice worth about 2× on its own, but failed on a real model
(Qwen2.5-0.5B, GSM8K) twice, with random and with data-built adapter
directions. Every result is here, failures included.

**Open research, pre-registered, failures included.** People, provers and
lab tests are now the slow, expensive part of adapting a model. This
repository counts that feedback in bits and asks two questions:

- **LastAsk**: when can we *prove* that the next yes-or-no answer cannot
  change a decision? An exact, necessary-and-sufficient stopping receipt
  for any decision that adds up binary answers, plus a training term that
  makes the receipt shorter.
- **BitCut**: can a frozen model be adapted from single yes-or-no verifier
  checks, with no backpropagation through the learner, by keeping an exact
  Bayesian posterior over a tiny adapter and asking only the most
  informative checks?

[Project page](https://adarshj173.github.io/lastask/) ·
[Live LastAsk demo](https://adarshj173.github.io/lastask/demo/) ·
[BitCut toy demo](https://adarshj173.github.io/lastask/demo/bitcut.html) ·
[Paper (HTML)](https://adarshj173.github.io/lastask/paper/) ·
[Paper (PDF)](https://adarshj173.github.io/lastask/paper/lastask-bitcut-paper.pdf) ·
[Pre-registration](PREREGISTRATION.md) ·
[Full results](RESULTS.md) ·
[Cite](CITATION.cff) ·
[Demo video](https://adarshj173.github.io/lastask/media/lastask-demo.mp4) ([Drive](https://drive.google.com/file/d/1x9jyNlSFvF7aqE0_c4QkWjA76frRwlFP/view), [scripts](video/)) ·
[Slides](https://adarshj173.github.io/lastask/deck/) ([source](deck/)) ·
[Flashcards](https://adarshj173.github.io/lastask/media/lastask-bitcut-flashcards.pdf) ([source](flashcards/))

On Hugging Face:
[LastAsk MovieLens 1M model](https://huggingface.co/AAJ007/lastask-movielens-1m) ·
[results dataset](https://huggingface.co/datasets/AAJ007/lastask-bitcut-results) ·
[Phase 2 adapters](https://huggingface.co/AAJ007/bitcut-qwen2.5-0.5b-gsm8k-adapters) (research artifacts from a failed test, not for use) ·
[LastAsk demo Space](https://huggingface.co/spaces/AAJ007/lastask-demo)

## Results at a glance

| Experiment | Result | Verdict |
|---|---|---|
| LastAsk, MovieLens 100K / 1M (41,904 episodes per variant) | 50.3% / 44.8% fewer rating requests than the same network with exact stopping, for −0.18 / −0.21 accuracy points; 0 early answers differ from the full-information answer | Receipt exact; learned objective only slightly ahead of top-8 pruning |
| BitCut Phase 1, toy world (pre-registered) | Particle collapse at K = 32 with 256 particles | **Failed** all 4 criteria as written |
| BitCut Phase 1b, toy world, unseen seeds (pre-registered) | 23× to 91× fewer verifier calls to 90% accuracy than tuned GRPO and ES; active query choice read as 1.4× to 2× over passive Bayes | **3 of 4 passed**; active choice (P2) failed |
| BitCut Phase 4, toy world, new seeds 20–24 (pre-registered) | The P2 question again, scored every 4 calls instead of on a √2 grid: active choice needs 1.94× to 2.11× fewer calls than passive Bayes | **P2 passed** at every K (bar 1.5×) |
| BitCut Phase 2, Qwen2.5-0.5B-Instruct on GSM8K (pre-registered) | An adapter in a random 8 or 32-direction slice of the MLP weights, fit on all 32,768 labels, re-ranks no better than the base model (47.3–47.8% vs 47.9%); every learner ends below the base; BitCut's adapter in the weights cuts greedy accuracy from 46.2% to 1.5% | **Failed**: signal gate, P4 and transfer test fail; placebo control (P3) passes |
| BitCut Phase 3, Qwen2.5-0.5B-Instruct on GSM8K (pre-registered) | Same test with adapter directions built from labelled answers on 512 validation prompts: fit on all pool labels, it re-ranks test answers at 47.1% (K = 8) and 47.3% (K = 32) vs 47.9% for the base; +4.1 points on the 512 prompts that built it, so it overfits that split | **Failed** the signal gate at both K; stopped there as pre-registered |

**What the evidence supports.** The exact receipt is solid and cheap to
audit. Bayesian inference over a small adapter is far more call-efficient
than policy gradients *when the subspace is known to contain a better
model*. On a real model, neither a random subspace (Phase 2) nor one built
from 512 labelled prompts (Phase 3) did, so the open problem is finding a
subspace that carries signal; and BitCut needs a guard against
drifting to large adapters when its features predict nothing. Every one
of these claims, and every failure, is in [RESULTS.md](RESULTS.md) with
the raw numbers.

![Phase 1b learning curves: BitCut and passive Bayes reach 90% within a few hundred verifier calls; tuned GRPO and ES do not](figs/out/fig_p1b_curves.png)

![Phase 2 on Qwen2.5-0.5B: every learner ends below the base model](figs/out/fig_p2_curves.png)

## Quickstart

    git clone https://github.com/AdarshJ173/lastask && cd lastask
    pip install -r requirements.txt        # NumPy only for the CPU experiments
    python -m unittest discover -s tests -t .
    python -m bitcut.run tune && python -m bitcut.run main && python -m bitcut.report   # Phase 1, ~7 min on 4 cores
    python -m bitcut.run main_1b                                                         # Phase 1b, ~35 min
    python figs/make_figs.py && python figs/phase2_figs.py                               # every figure from committed results

Phases 2 and 3 need one GPU for sampling, features and the transfer test
(`phase2/gpu.py`, versions in `phase2/requirements-gpu.txt`); the steps
are in [RESULTS.md](RESULTS.md#reproduce). The LastAsk prototype below
runs on the Python standard library.

## Repository layout

| Path | What it holds |
|---|---|
| `lastask.py`, `demo.py`, `study.py`, `reuse.py` | LastAsk receipt checker, demo and MovieLens study (original prototype, below) |
| `bitcut/` | Particle posterior, BALD query choice, GRPO, ES and placebo baselines, toy world and Phase 2 runner (NumPy) |
| `phase2/` | GPU side of Phases 2 and 3: Qwen2.5-0.5B sampling, gradient features, data-built directions (`dirs`), transfer test; summaries and post-hoc diagnostics |
| `results/` | Raw per-run results for Phases 1, 1b and 4; aggregated Phase 2 and Phase 3 results and exact environment |
| `PREREGISTRATION.md` | Criteria for Phases 1, 1b, 2, 3 and 4, committed before each run |
| `paper/`, `figs/` | Paper source and build script; figure scripts and rendered figures |
| `docs/` | The GitHub Pages site: project page, live demo (`docs/demo/`), web paper, PDF, `llms.txt` |
| `webdemo/` | Exports the demo model from MovieLens 1M and checks the JavaScript port against the Python |
| `deck/` | The slide deck source (one offline HTML file) |

## Cite

    @techreport{lastask2026,
      title  = {Counting the Bits: An Exact Stopping Receipt for Binary Feedback
                and a Pre-registered Test of Bayesian Subspace Post-Training},
      author = {Jagannath, A. Adarsh},
      year   = {2026},
      url    = {https://adarshj173.github.io/lastask/paper/}
    }

Code and text are MIT-licensed. MovieLens ratings are not redistributed
and are not MIT-licensed. GSM8K is MIT; Qwen2.5-0.5B-Instruct is
Apache-2.0. Written with the help of an AI assistant under the author's
direction; every number is read from a committed result file. Preprint,
not peer reviewed; no claim of priority for the stopping arithmetic.

---

# LastAsk: learning when to stop asking

**Research prototype, not a claim of priority.** LastAsk separates two questions: can we prove that further feedback cannot change a particular model's binary decision, and can we train a useful model to reach that point sooner? The first has an exact answer for this model family. The second has mixed empirical evidence.

## Try it

Run these in the extracted LastAsk folder. The checker and demo use only Python's standard library.

    python demo.py
    python lastask.py
    python -m unittest

The interactive example uses fictional movie preferences and hand-set weights to make the logic visible. The separate neural network experiments below use real historical ratings. To plug in your own model:

    from lastask import decide
    votes = [1, 1, -1, -1]
    receipt = decide(-1, [2, 8, -3, 1], lambda i: votes[i])
    print(receipt)

Only index 1 is read. After that vote the score is 7 with at most 6 points left to move. Even if all three other answers oppose it, the final score is at least 1. An unasked answer need never leave a user's device. This is data minimization, not differential privacy.

## What we built

Imagine choosing whether to recommend a particular movie. We know the identities of 16 other movies a person has rated, but not their ratings. We can request one like/dislike at a time. We want to reproduce the decision we would have made with all 16, not merely stop when a probability looks high.

**Neural coefficient generator.** For every target and candidate movie pair, a shared 6-input, 12-hidden-unit tanh network generates one signed weight. Its features are the candidate and target smoothed mean votes, scaled residual association, log co-rating count, absolute candidate mean and a constant. A learned affine transform of the target mean supplies a bias. All population statistics come from separate reference users. Weights never depend on the current user's unobserved votes. The model is nonlinear in context but additive in feedback.

**Receipt.** Round the bias and weights after multiplying by one million. Let C be the integer bias plus contributions already read and R the sum of absolute unread weights. Every completion scores between C−R and C+R, and both endpoints are attainable by choosing the signs independently. Return positive if C−R ≥ 0, negative if C+R < 0. Otherwise two completions still disagree. This proves the stopping rule is necessary and sufficient for the current information, not that the question order is optimal. The reference checker uses Python integers; the batched benchmark uses bounded int64 values. The guarantee is for the frozen integer model, not its floating-point precursor, a retrained network or the person's actual opinion.

**Training for short receipts.** Standard training uses binary logistic loss on the full score. At each step also consider the k largest absolute weights, cycling k from 4 through 12. For target sign z, revealed votes y and prefix P, define the worst signed margin:

    m = z × (bias + sum over P of w_i × y_i) − sum outside P of |w_i|
    loss = softplus(−z × full_score) + λ × softplus(−m)

The second term rewards getting the true label right even if every remaining answer turns against it. We differentiate through the selected weights but not the discrete ordering. It is a surrogate, not a direct minimizer of question count. A model can improve this objective by ignoring people, so the no-feedback control is essential. At inference we read largest absolute weights first; answers change when we stop, not the single-target order.

## Results from this run

Three user splits, eight randomly sampled episodes per test user per split. Each row uses the same 5,664 MovieLens 100K and 36,240 MovieLens 1M episodes. These are repeated offline simulations, not 41,904 unique people or live interviews. Accuracy is agreement with the withheld target rating (4 or 5 stars means positive). Questions are mean binary ratings read, out of 16.

| Model | 100K asks | 100K accuracy | 1M asks | 1M accuracy |
|---|---:|---:|---:|---:|
| Population prior only | 0 | 64.74% | 0 | 69.85% |
| Ordinary network, read all | 16 | 68.34% | 16 | 72.09% |
| Same network, exact stop | 6.21 | 68.34% | 5.08 | 72.09% |
| Keep 12 largest weights, exact stop | 4.93 | 68.36% | 4.17 | 72.08% |
| Keep 8 largest weights, exact stop | 3.02 | 67.58% | 2.62 | 71.84% |
| Halve all vote weights, exact stop | 3.72 | 67.67% | 2.97 | 71.73% |
| LastAsk λ = 0.1, exact stop | 3.09 | 68.17% | 2.81 | 71.89% |
| LastAsk λ = 0.3, exact stop | 2.00 | 67.55% | 1.57 | 71.70% |

**Main comparison.** At λ = 0.1, requests dropped 50.3% and 44.8% compared with the ordinary network already using exact stopping. Accuracy fell 0.18 and 0.21 percentage points. Approximate paired 95% user-bootstrap intervals for the accuracy changes were [−0.85, +0.47] and [−0.42, −0.003] points. The corresponding intervals for questions saved were [3.02, 3.23] and [2.24, 2.31]. These descriptive intervals condition on the fitted models, cluster repeated appearances by user and do not include full retraining uncertainty. No equivalence margin was preregistered.

**The strongest objection.** On 1M, simple top-eight pruning asked fewer questions than λ = 0.1 and trailed by only 0.047 percentage points (paired interval for LastAsk minus pruning: −0.16 to +0.25 points). On 100K the difference was +0.58 points [−0.04, +1.17]. Neither establishes a reliable win. There was no exhaustive tuning of competing methods. A simpler approach may be preferable.

**Exactness versus usefulness.** Every early answer matched its own all-votes model in all 41,904 episodes per variant. Simply stopping the ordinary network at eight votes disagreed with its full answer 6.20% and 3.73% of the time. On 1M the λ = 0.1 model made 44.68% of decisions without any votes and differed from the population baseline on just 9.51%. Yet it gained 2.04 accuracy points over that baseline. Exactness alone would also be achieved by a constant classifier.

**Order matters.** On 1M, λ = 0.1 used 4.69 answers in shuffled order, 2.81 by absolute weight, and would need at least 1.85 on average if it knew which votes supported the winner in advance. That last number is not deployable: for a known winning sign, revealing a supporting vote improves its worst-case margin by twice its absolute weight, while an opposing vote improves it by zero. Sorting the supporting votes first thus gives the shortest hindsight proof.

**Reuse changes the economics.** In a separate stress test, eight targets share a pool of 16 answers. At each step choose the vote removing the largest summed fraction of remaining weight across unresolved targets. With λ = 0.1 this needed 9.27 and 9.06 distinct ratings on average, versus 12.53 and 11.23 for ordinary training. The larger single-decision savings cannot be multiplied by eight. This stress test samples one 24-movie set per eligible test user and averages the three split means. It excludes users with fewer than 24 ratings.

## Reproduce the research

Tested on CPU with Python 3.14.8 and NumPy 2.5.5. Allow roughly 1 GB of working memory or more. Review the dataset terms before downloading; the study commands download the public research datasets into memory and check SHA-256. No ratings are distributed. The one exception to "no checkpoints" is the live demo: `docs/demo/model.json` holds the seed-0 LastAsk network weights (6×12 + 12 + 2 numbers) and per-film and per-pair averages over the reference users for 88 films, never an individual rating. It is rebuilt with `python webdemo/export.py ML1M_DIR docs/demo/model.json` and checked with `node webdemo/check.mjs`.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python study.py 100k
    python study.py 1m
    python summarize.py
    python reuse.py 100k
    python reuse.py 1m

Alternatively give study.py the option --path followed by a local u.data or ratings.dat, and reuse.py the same path as its second positional argument. Do not run with Python assertions disabled. Different numerical libraries can slightly alter training. The two summary CSVs and two reuse CSVs are included. Per-user CSVs and trained NPZ files are regenerated locally, not included. The study CSV field row is a zero-based user index; keep local outputs private.

Seeds 0, 1, 2 partition users into roughly 50% reference, 25% training and 25% test. Per split, training samples 14 episodes per training user. Each episode draws 17 distinct rated movies without replacement, one target plus 16 possible questions. Episodes may overlap. Training uses 800 Adam steps with batches of 128. We use no per-user test labels to fit parameters. This is not a chronological forecast: membership in the rated set is known, and the data are self-selected. Both datasets come from the same service. No actual annotation time, GPU cost, end-to-end RLHF improvement, recursive self-improvement or cross-domain generalization was measured.

**Tests.** The standard-library suite checks 70,000 small combinations of weights, biases and votes including ties, negative weights and zero weights, plus invalid inputs. The benchmark checks full-score agreement and stopping counts against the independent callback implementation. Shared evaluation also checks all target decisions against the fully revealed scores.

## Research context and next falsification

The motivating product analogy is [TypeSafe's Jev](https://docs.typesafe.ai/introduction): ask for a decision rather than generated prose. LastAsk is not a reproduction of Jev. Its output is a decision plus the interval that justifies ending feedback collection.

- [Stochastic Boolean function evaluation](https://www.alphaxiv.org/abs/1303.0726) already studies paying to reveal bits of a threshold function. The stopping arithmetic is not a new theorem.
- [Certain predictions](https://arxiv.org/abs/2005.05117) considers decisions unchanged across repairs of incomplete data. [Robust active preference elicitation](https://arxiv.org/abs/2003.01899) optimizes recommendations under uncertain preferences, a different objective from reproducing a fixed scorer.
- [Active label cleaning](https://www.alphaxiv.org/abs/2109.00574) prioritizes reannotation, while [closed-loop label correction](https://www.alphaxiv.org/abs/2603.13894) learns to correct noisy labels. Here the human votes are unseen inputs, not suspect training labels.
- [LazyGBM](https://www.mdpi.com/2227-7390/14/13/2343) also uses residual capacity to guarantee unchanged output. [AFABench](https://arxiv.org/abs/2508.14734) situates this within the broader cost of acquiring features.

The testable contribution is the combination of a neural vote-weight generator, an adverse-completion training objective and an auditable stopping receipt. This search does not establish priority. The next experiment should freeze a protocol on a new domain, for example human comparisons of assistant answers, and compare matched-accuracy curves against tuned pruning, shrinkage and learned acquisition. Reject the stronger claim unless the method reduces requests by at least 20% over the best simple baseline with a one-sided accuracy-loss bound below 0.5 percentage points, including on users whose preferences differ from the majority. The current evidence does not clear that bar.

## Data and license

Code and documentation: MIT. The data are separate and **not** MIT licensed. See [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), [100K conditions](https://files.grouplens.org/datasets/movielens/ml-100k/README), [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) and [1M conditions](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt). No endorsement is implied. Do not redistribute the ratings or use them commercially without the required permission.

Dataset acknowledgment: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4, Article 19. [DOI](https://doi.org/10.1145/2827872).
