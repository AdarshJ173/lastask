# Flashcard content for the LastAsk & BitCut deck.
# Every number here is read from README.md, RESULTS.md, PREREGISTRATION.md
# and results/ in this repository. build.py turns this into HTML; render.mjs
# turns the HTML into flashcards.pdf.
#
# Card fields: sec (section), q (question), a (answer, HTML), v (visual key
# or None), t (one-line takeaway or None).

S1 = "The big picture"
S2 = "LastAsk"
S3 = "BitCut"
S4 = "BitCut on a real model"
S5 = "How it was built"
S6 = "Hard questions"
S7 = "What's next"

CARDS = [
# ---------------------------------------------------------------- big picture
dict(sec=S1, q="What is this project, in one sentence?",
 a="""<p>It asks one question: <b>how little feedback does an AI model really need?</b></p>
<p>It has two separate parts that attack that question from two sides:</p>
<ul><li><b>LastAsk</b> works out when you can <b>stop asking</b> questions, with proof.</li>
<li><b>BitCut</b> tries to <b>teach a model</b> using only yes-or-no checks, and as few of them as possible.</li></ul>""",
 v="twoparts", t="Two ideas, one goal: ask less, learn the same."),

dict(sec=S1, q="Why does feedback matter so much?",
 a="""<p>Computers are cheap and fast. <b>Feedback is slow and expensive.</b></p>
<p>Feedback means a person saying "good" or "bad", a math checker saying "correct" or "wrong", or a lab test giving a result. Each one costs time or money.</p>
<p>When you adapt an AI model to a new job, waiting for that feedback is now often the slowest, priciest part. So every question you <b>don't</b> need to ask is a saving.</p>""",
 v=None, t="Every question you skip saves someone's time."),

dict(sec=S1, q="What is a \"bit\" of feedback?",
 a="""<p>A yes-or-no answer carries <b>at most one bit</b> of information. That's the smallest possible unit.</p>
<p>Think of the game <b>20 Questions</b>. Each yes/no answer can cut the possibilities in half, at best. A good player picks questions that split the options evenly. A bad one wastes answers.</p>
<p>This project counts feedback in bits, so it can say exactly how much information it paid for.</p>""",
 v="bit", t="One yes/no = at most one bit. We count them."),

dict(sec=S1, q="LastAsk and BitCut: how are they different?",
 a=None, v="compare", t="BitCut is a separate extension, not part of LastAsk."),

dict(sec=S1, q="What's the honest scorecard, at a glance?",
 a=None, v="scorecard", t="One solid result, one promising toy result, one real-model failure."),

# ---------------------------------------------------------------- LastAsk
dict(sec=S2, q="What problem does LastAsk solve?",
 a="""<p>Say an app wants to decide: <b>should we recommend this movie to you?</b></p>
<p>It knows 16 other movies you've rated, but not what you thought of them. It can ask "did you like this one?" one movie at a time.</p>
<p>The goal: reach <b>exactly the same decision</b> it would make after asking all 16, while asking as few as possible.</p>""",
 v="movies", t="Same decision as asking everything, with fewer questions."),

dict(sec=S2, q="How does LastAsk know it can stop?",
 a="""<p>Every answer adds or subtracts points. Keep two numbers:</p>
<ul><li><b>C</b> = the score so far</li><li><b>R</b> = the most points all the unasked questions could still move it</li></ul>
<p>If <b>C &minus; R &ge; 0</b>, the answer is YES no matter what comes next. If <b>C + R &lt; 0</b>, it's NO no matter what. Otherwise, keep asking.</p>
<p>Like a cricket chase: once no number of remaining balls can change the result, the match is decided.</p>""",
 v="receipt", t="Stop the moment the remaining answers can't flip the result."),

dict(sec=S2, q="Can you show me a tiny example?",
 a="""<p>Starting score (bias): <b>&minus;1</b>. Four questions with weights <b>2, 8, &minus;3, 1</b>.</p>
<p>Ask the biggest one first (weight 8). The answer is "yes", so the score becomes <b>&minus;1 + 8 = 7</b>.</p>
<p>The other three can move it by at most <b>2 + 3 + 1 = 6</b>. Even if all three go against us, the score is still at least <b>7 &minus; 6 = 1</b>.</p>
<p>So the answer is YES after <b>1 question instead of 4</b>.</p>""",
 v="example", t="One question was enough. The other three can't change it."),

dict(sec=S2, q="What is the \"receipt\"?",
 a="""<p>The receipt is the proof that stopping was safe: the score so far, the most the rest could move it, and the decision.</p>
<p>All weights are turned into <b>whole numbers</b> (multiplied by one million and rounded), so there are no rounding errors. Anyone can check the receipt with simple addition.</p>
<p>The rule is <b>exact</b>: it stops if and only if no remaining answers could change the decision.</p>""",
 v=None, t="A receipt anyone can check with a calculator."),

dict(sec=S2, q="What exactly does the receipt guarantee, and what not?",
 a="""<ul><li><b>Guaranteed:</b> the early answer equals what <b>this same frozen model</b> would say after reading every answer.</li>
<li><b>Not guaranteed:</b> that the model is right about you, that it asked questions in the best possible order, or that a retrained model would agree.</li></ul>
<p>It proves the decision won't change. It doesn't prove the decision is good. That's what the accuracy numbers are for.</p>""",
 v=None, t="It proves \"won't change\", not \"is correct\"."),

dict(sec=S2, q="Which question does it ask first?",
 a="""<p>The one with the <b>biggest weight</b>: the answer that can move the score the most.</p>
<p>Order matters a lot. On MovieLens 1M, the LastAsk model needed:</p>
<ul><li><b>4.69</b> questions in random order</li><li><b>2.81</b> questions biggest-weight-first</li><li><b>1.85</b> if it magically knew the answers ahead (impossible, just a floor)</li></ul>""",
 v="order", t="Biggest question first: 4.69 down to 2.81."),

dict(sec=S2, q="What's the model behind the decisions?",
 a="""<p>A <b>small neural network</b> (6 inputs, 12 hidden units) looks at each pair of movies and gives one weight: how much your opinion of movie A says about movie B.</p>
<p>It uses public facts only, like how popular a movie is and how often two movies are rated together. It never peeks at your unasked answers.</p>
<p>The final score is a simple sum of weights times your yes/no answers. That simple sum is what makes the exact receipt possible.</p>""",
 v=None, t="Smart weights, simple sum. The sum makes proof possible."),

dict(sec=S2, q="How did training make it ask fewer questions?",
 a="""<p>Normal training only asks: "is the final answer right?"</p>
<p>LastAsk adds a second goal: <b>"be right even if every remaining answer turns against you."</b> That pushes the model to become confident earlier, from fewer answers.</p>
<p>A knob called <b>&lambda;</b> (lambda) sets how hard it pushes. &lambda; = 0.1 was the main setting.</p>""",
 v=None, t="Train it to be right even in the worst case."),

dict(sec=S2, q="What data was it tested on?",
 a="""<ul><li><b>MovieLens 100K</b> and <b>MovieLens 1M</b>: public, real historical movie ratings used in research.</li>
<li>4 or 5 stars counts as "liked".</li>
<li><b>41,904</b> simulated episodes per model (5,664 + 36,240), over three different user splits.</li></ul>
<p>These are offline simulations on old ratings, not live interviews with 41,904 people.</p>""",
 v=None, t="Real ratings, simulated questioning."),

dict(sec=S2, q="What were the results?",
 a=None, v="lastask_results", t="About half the questions, for about 0.2 points of accuracy."),

dict(sec=S2, q="Did it ever stop too early?",
 a="""<p><b>Never.</b> In all 41,904 episodes per model, every early answer matched the model's own answer after reading all 16 votes.</p>
<p>Compare a naive shortcut: just stop the ordinary model after 8 votes. That gave a <b>different answer 6.20% (100K) and 3.73% (1M)</b> of the time.</p>""",
 v="exact", t="0 wrong early stops, out of 41,904."),

dict(sec=S2, q="What did NOT work as well as hoped?",
 a="""<p>A much simpler trick came close: <b>keep only the 8 biggest weights</b> and use the same exact stop.</p>
<ul><li>MovieLens 1M: top-8 asked <b>2.62</b> questions at <b>71.84%</b>. LastAsk asked <b>2.81</b> at <b>71.89%</b>. A tie, within noise.</li>
<li>MovieLens 100K: LastAsk was 0.58 points more accurate, but that wasn't statistically reliable either.</li></ul>
<p>So the learned training goal is <b>only slightly ahead</b> of simple pruning, if at all.</p>""",
 v=None, t="The receipt is solid. The training trick barely beats a simple shortcut."),

dict(sec=S2, q="Where could LastAsk be useful?",
 a="""<p>Anywhere a yes/no decision is a <b>weighted sum of yes/no answers</b>, and each answer costs someone's time:</p>
<ul><li><b>App onboarding:</b> ask a new user fewer "do you like X?" questions.</li>
<li><b>Surveys and screening forms:</b> stop once the outcome is settled.</li>
<li><b>Labeling data for AI:</b> stop collecting votes on an item once more votes can't change its label.</li>
<li><b>Privacy:</b> an answer that's never asked never leaves the person's phone.</li></ul>""",
 v=None, t="Wherever answers are costly and the decision is a sum."),

dict(sec=S2, q="What's the best use case, honestly?",
 a="""<p><b>Collecting human judgments when you need an audit trail.</b></p>
<p>For example, a team gathering people's yes/no ratings to train or check an AI. Each stop comes with a receipt anyone can verify, and you only ask people what actually matters.</p>
<p>The savings are proven only on movie ratings so far. A new domain would need its own test.</p>""",
 v=None, t="Costly human answers + a need for proof = best fit."),

# ---------------------------------------------------------------- BitCut
dict(sec=S3, q="What is BitCut?",
 a="""<p>BitCut tries to <b>improve a frozen AI model</b> using only yes-or-no checks ("is this answer correct?").</p>
<p>It doesn't retrain the whole model. It tunes a <b>tiny set of dials</b> (an "adapter") and keeps a running list of every dial setting that still fits the evidence.</p>
<p>Then it asks only the checks that would teach it the most.</p>""",
 v=None, t="Tune a few dials using as few yes/no checks as possible."),

dict(sec=S3, q="What do \"frozen model\", \"adapter\" and \"verifier\" mean?",
 a="""<ul><li><b>Frozen model:</b> the main AI model. All its settings (half a billion in the model we tested) are locked; we never change them.</li>
<li><b>Adapter:</b> a small add-on with just <b>K</b> dials (K was 4 to 32 here) that nudges the model's choices.</li>
<li><b>Verifier:</b> anything that answers "correct?" with yes or no: a person, a math checker, a test suite.</li>
<li><b>Verifier call:</b> one such yes/no check. This is what we try to save.</li></ul>""",
 v=None, t="Locked model, small dials, yes/no checker."),

dict(sec=S3, q="How does BitCut work, step by step?",
 a=None, v="loop", t="Guess, ask the most useful check, update, repeat."),

dict(sec=S3, q="Is there a simple way to picture it?",
 a="""<p>Think of a <b>detective with 1,024 suspects</b>.</p>
<p>Each suspect is one possible dial setting. The detective asks the question the suspects disagree about most. Every answer makes some suspects much less likely.</p>
<p>When too few suspects are left, the detective makes new similar ones nearby (so the list doesn't collapse). When no question is worth asking anymore, the detective names the <b>average</b> of the likely suspects.</p>""",
 v=None, t="1,024 suspects, the sharpest question each time."),

dict(sec=S3, q="What was BitCut compared against?",
 a="""<ul><li><b>GRPO:</b> the popular trial-and-error method used to train reasoning models. Try several answers, push toward the ones that scored above average.</li>
<li><b>ES</b> (evolution strategies): wiggle the dials randomly, keep the wiggles that score better.</li>
<li><b>Passive Bayes:</b> BitCut's exact same bookkeeping, but it asks <b>random</b> checks. This shows whether choosing checks smartly matters.</li>
<li><b>Placebo:</b> GRPO with shuffled rewards, so it learns nothing real.</li></ul>
<p>GRPO and ES were tuned for their best settings. BitCut was not.</p>""",
 v=None, t="Fair fight: baselines tuned, BitCut not."),

dict(sec=S3, q="What does \"pre-registered\" mean, and why bother?",
 a="""<p>Before running any experiment, the pass/fail rules were <b>written down and committed</b> to the repository. Results can't quietly move the goalposts.</p>
<p>It's like calling your shot in pool before you take it.</p>
<p>Every phase (1, 1b, 2, 3) was pre-registered, and every failure is reported in full.</p>""",
 v=None, t="Rules first, results second. No moving goalposts."),

dict(sec=S3, q="What were the four pass/fail checks?",
 a=None, v="pchecks", t="P1 is the main claim. If P1 fails, the idea is dead."),

dict(sec=S3, q="What was the \"toy world\" test?",
 a="""<p>A made-up mini world on a normal CPU, where the right answer follows a hidden rule that lives in <b>K</b> directions (K = 4, 8, 16, 32).</p>
<ul><li>Each question has 8 possible answers. A learner checks one at a time.</li>
<li>The goal: <b>90% accuracy</b> on fresh questions, with as few checks as possible (budget 4,096).</li>
<li>Controls: a "lookup" world with no rule at all (nothing should learn), and a placebo learner.</li></ul>""",
 v=None, t="A cheap, controlled world to see if the idea can work at all."),

dict(sec=S3, q="Phase 1: what happened?",
 a="""<p><b>It failed all four checks as written.</b></p>
<ul><li>At K = 32, BitCut's 256 "suspects" all agreed with each other too early (<b>particle collapse</b>). It stopped asking and got stuck near <b>60%</b>.</li>
<li>The placebo rule said "never gains more than 3 points" across hundreds of checkpoints. A learner with no real information drifted up by as much as <b>+48</b> points by pure luck on a few seeds. The rule should have used the typical (median) result.</li></ul>
<p>At K = 8 and 16 it was already far ahead of GRPO and ES.</p>""",
 v=None, t="Failed as written, for two specific, fixable reasons."),

dict(sec=S3, q="Phase 1b: what changed and what happened?",
 a="""<p>Fixed in writing before running: <b>1,024 suspects instead of 256</b>, more refresh steps, a median-based placebo rule, and <b>brand-new test seeds</b> never seen before.</p>
<p>Result: <b>3 of 4 checks passed.</b> BitCut reached 90% on every seed at every K.</p>""",
 v="p1b", t="Checks to reach 90%: BitCut 45 to 181. GRPO and ES mostly never got there."),

dict(sec=S3, q="So how much better was BitCut in Phase 1b?",
 a="""<ul><li><b>91&times;, 45&times; and 23&times;</b> fewer checks than tuned GRPO and ES at K = 8, 16 and 32. These are <b>lower bounds</b>: the baselines mostly never reached 90% within 4,096 checks, so they were counted as 4,096.</li>
<li><b>Amplification 2.6 to 2.8:</b> each bit it paid for predicted more than 2.5 bits about new questions.</li>
<li>The placebo and lookup controls stayed at chance, so the test harness was sound.</li></ul>""",
 v=None, t="Tens of times fewer checks, in the toy world."),

dict(sec=S3, q="What failed in Phase 1b, and what does it mean?",
 a="""<p><b>P2 failed.</b> Choosing checks smartly beat random checks by only <b>2.0&times; at K = 8 and 1.4&times; at K = 16 and 32</b>. The bar was 1.5&times;.</p>
<p>Meaning: the big win comes from the <b>Bayesian bookkeeping</b> (keeping track of every plausible dial setting), not from clever question choice. The "bit-cutting" part is real but modest.</p>
<p>As pre-registered, the claim was narrowed to match.</p>""",
 v=None, t="The bookkeeping is the engine. Smart questions are a small bonus."),

dict(sec=S3, q="What are the catches in the toy-world win?",
 a="""<ul><li>Learners were <b>handed the exact directions</b> that contain the rule. Real models don't come with that.</li>
<li>BitCut's assumptions matched the toy world's design closely.</li>
<li>BitCut used <b>tens of thousands of times more computing</b> than GRPO. It only pays off when a check (a person, a slow prover, a robot) costs far more than computer time.</li>
<li>In a world where 30% of the rule was outside the given directions, every learner topped out near 75%.</li></ul>""",
 v=None, t="A big win under generous conditions. A real model is the true test."),

# ---------------------------------------------------------------- Phase 2
dict(sec=S4, q="Phase 2: what was the real-model test?",
 a="""<ul><li><b>Model:</b> Qwen2.5-0.5B-Instruct, a small open AI model.</li>
<li><b>Task:</b> GSM8K, grade-school math word problems. The checker compares the final number with the right answer.</li>
<li>The model wrote <b>8 answers</b> to each of 5,927 problems (47,416 answers).</li>
<li>Learners tune a few dials (K = 8 or 32 <b>random directions</b> inside the model's weights) to <b>pick the right answer out of the 8</b>.</li></ul>""",
 v=None, t="Real model, real math, real checker."),

dict(sec=S4, q="Was there anything to learn in those random directions?",
 a="""<p><b>No.</b> Before trusting any learner, we checked the best possible case: dials fitted using <b>all 32,768 labels</b> at once.</p>
<p>Even that couldn't beat the model just picking its own most confident answer. The pre-registered "signal gate" needed a <b>2-point</b> gain. It lost by 0.1 to 0.6 points.</p>""",
 v="ceiling", t="Even the best possible dials learned nothing. The gate failed."),

dict(sec=S4, q="How did the learners do on the real model?",
 a=None, v="p2learners", t="Every learner ended below doing nothing. It was fitting noise."),

dict(sec=S4, q="What happened when the dials went into the model?",
 a="""<p>This was the "transfer test": put the learned dials into the model and let it solve problems normally.</p>
<p>Accuracy collapsed from <b>46.2% to 1.5%</b>.</p>
<p>Why: with nothing real to learn, BitCut's average guess drifted to a <b>huge</b> setting, about <b>23 times larger</b> than the all-labels fit. And its stop rule still fired, as if it were confident.</p>""",
 v="transfer", t="Huge dials broke the model: 46.2% to 1.5%."),

dict(sec=S4, q="Did anything pass in Phase 2?",
 a="""<p><b>Yes: the placebo check (P3).</b> The shuffled-reward learner gained nothing (median change <b>&minus;5.5</b> and <b>&minus;4.8</b> points), so the test setup itself was honest.</p>
<p>Everything else failed or had nothing to learn:</p>
<ul><li>Signal gate: fail at both K, so P1 and P2 are "no signal to learn", not pass or fail.</li>
<li>P4 amplification: fail (&minus;0.76 and &minus;3.80, it made things worse).</li>
<li>Transfer test: fail.</li></ul>""",
 v=None, t="The test was fair. The idea failed this test."),

dict(sec=S4, q="What did Phase 2 teach us?",
 a="""<ol><li><b>The bottleneck moved.</b> Before asking "can BitCut find the right dials fast?", you need dials that can matter at all. Random directions didn't.</li>
<li><b>BitCut needs a safety guard.</b> When nothing predicts the answer, it drifts to huge settings and still stops. It needs a size limit and a "is there any signal?" check first.</li>
<li><b>The Phase 1b win holds only in the toy world</b>, where the right directions are known.</li></ol>""",
 v=None, t="Find directions with signal first. Then add a guard."),

dict(sec=S4, q="Phase 3: what's being tried now?",
 a="PHASE3", v=None, t=None),

# ---------------------------------------------------------------- built
dict(sec=S5, q="How was it built, and with what?",
 a="""<ul><li><b>Python</b> throughout. LastAsk's checker needs only the standard library.</li>
<li><b>NumPy</b> for the LastAsk study and all BitCut learners (CPU only).</li>
<li><b>PyTorch 2.4.1 + Hugging Face Transformers 4.46.3</b> for the real model in Phase 2, on <b>one rented RTX 4090 GPU</b> (RunPod, $0.34 an hour).</li>
<li><b>GitHub</b> for the code, a GitHub Pages site, and a 9-page paper.</li></ul>""",
 v=None, t="Mostly NumPy on a CPU. One cheap GPU for the real model."),

dict(sec=S5, q="What's in the repository?",
 a=None, v="repo", t="Everything needed to rerun every number."),

dict(sec=S5, q="How do we know the numbers are real?",
 a="""<ul><li>Every result is read from a <b>committed result file</b> in the repository (results/, RESULTS.md).</li>
<li>The pass/fail rules were committed <b>before</b> each run (PREREGISTRATION.md).</li>
<li>LastAsk's checker is tested on <b>70,000</b> small combinations of weights, votes and edge cases.</li>
<li>Anyone can rerun it: Phase 1 takes about 7 minutes on 4 CPU cores.</li></ul>""",
 v=None, t="Pre-registered, committed, rerunnable."),

# ---------------------------------------------------------------- hard questions
dict(sec=S6, q="Isn't LastAsk's stopping rule already known?",
 a="""<p><b>Yes, the arithmetic is.</b> Research on "stochastic Boolean function evaluation" studies paying to reveal bits of a decision like this. The project claims <b>no priority</b> for the stopping math.</p>
<p>What's new is the <b>combination</b>: a neural network that generates the weights, a training goal that shortens receipts, and an auditable receipt, tested together.</p>""",
 v=None, t="Known math, new combination."),

dict(sec=S6, q="Why not just keep the top 8 weights instead?",
 a="""<p>Fair point. That simple trick was <b>about as good</b> on MovieLens 1M, and no comparison showed a reliable win for LastAsk.</p>
<p>The bar set for the next test: LastAsk must ask <b>at least 20% fewer questions</b> than the best simple method, while losing <b>under 0.5 points</b> of accuracy. Current evidence does not clear that bar.</p>""",
 v=None, t="Top-8 is competitive. LastAsk hasn't beaten it reliably yet."),

dict(sec=S6, q="BitCut was 91&times; better. Does it beat RLHF and GRPO?",
 a="""<p><b>No, not shown.</b> The 91&times; was in a toy world where the learner was handed the exact right directions.</p>
<p>On a real model with random directions (Phase 2), BitCut and every other learner ended <b>below</b> the untouched model. And the 23&times; to 91&times; figures are lower bounds against baselines that never reached the target.</p>""",
 v=None, t="Toy-world win only. Don't oversell it."),

dict(sec=S6, q="If Phase 2 failed, is BitCut dead?",
 a="""<p><b>Not yet, but it's on notice.</b> Phase 2 failed mainly because the random directions held <b>no signal at all</b>: even the all-labels fit learned nothing. That tests the directions before it tests the learner.</p>
<p>It did expose a real flaw in BitCut (drifting to huge settings). Phase 3 tests directions built from data. If that gate fails too, the real-model case weakens a lot.</p>""",
 v=None, t="The directions failed first. BitCut's flaw is real too."),

dict(sec=S6, q="Why publish the failures?",
 a="""<ul><li>The rules were set in advance. Hiding failures would break that promise.</li>
<li>Failures show <b>where the real problem is</b>: Phase 1 pointed to particle collapse, Phase 2 pointed to the missing signal.</li>
<li>A clean negative result saves other people from repeating it.</li></ul>""",
 v=None, t="A failure that's measured is still knowledge."),

dict(sec=S6, q="Why have a placebo at all?",
 a="""<p>A learner fed <b>random rewards</b> can look like it improved. Phase 1 showed how that illusion happens: a learner with zero real information can <b>random-walk</b> into a lucky spot (by as much as +48 points in Phase 1).</p>
<p>The placebo is the control. If it "learns", the test is broken, and no other result counts.</p>""",
 v=None, t="If the placebo improves, don't trust anything."),

dict(sec=S6, q="Is people's data safe with LastAsk?",
 a="""<p>It helps with <b>data minimization</b>: a question that's never asked means that answer never leaves the person's device.</p>
<p>It is <b>not</b> differential privacy, and it doesn't hide the answers that are asked. The repository ships no ratings and no trained models. Anyone rerunning the study downloads MovieLens themselves, under its own terms.</p>""",
 v=None, t="Fewer questions, less data shared. Not a full privacy guarantee."),

dict(sec=S6, q="Was an AI involved in writing this?",
 a="""<p>Yes, and the repository says so openly: it was written with the help of an AI assistant <b>under the author's direction</b>.</p>
<p>What makes it trustworthy isn't who typed it. It's that the rules were committed first, every number comes from a committed result file, and anyone can rerun it.</p>""",
 v=None, t="Checkable beats trust-me."),

# ---------------------------------------------------------------- next
dict(sec=S7, q="What comes next?",
 a="""<ul><li><b>BitCut Phase 3:</b> directions built from labelled data. Gate first; stop if there's no signal.</li>
<li><b>BitCut fixes:</b> a size guard on the dials, and a signal check before trusting any adapter.</li>
<li><b>LastAsk on a new domain</b>, for example people comparing two AI answers, against tuned simple baselines with a pre-set 20% / 0.5-point bar.</li></ul>""",
 v=None, t="Find signal, add guards, test LastAsk where it matters."),

dict(sec=S7, q="What are the key words to remember?",
 a=None, v="glossary", t=None),

dict(sec=S7, q="If you remember one card, make it this one",
 a=None, v="summary", t=None),
]
