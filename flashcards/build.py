"""Build flashcards/flashcards.html from cards.py.

Usage: python3 flashcards/build.py   (then: node flashcards/render.mjs)

Fonts: Inter and Inter Display (SIL OFL) are read from the system font
folder and inlined, so the HTML renders the same offline. The Phase 3 card
is filled from RESULTS.md at build time: if RESULTS.md has a Phase 3
section, its verdict line is shown; otherwise the card says "in progress".
"""
import base64, html, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cards import CARDS  # noqa: E402

FONT_DIR = os.environ.get("INTER_DIR", "/usr/share/fonts/opentype/inter")
FONTS = [("Inter", 400, "Inter-Regular.otf"), ("Inter", 500, "Inter-Medium.otf"),
         ("Inter", 600, "Inter-SemiBold.otf"), ("Inter", 700, "Inter-Bold.otf"),
         ("Inter Display", 600, "InterDisplay-SemiBold.otf"),
         ("Inter Display", 700, "InterDisplay-Bold.otf"),
         ("Inter Display", 800, "InterDisplay-ExtraBold.otf")]


def font_css():
    out = []
    for fam, w, fn in FONTS:
        p = os.path.join(FONT_DIR, fn)
        if not os.path.exists(p):
            continue
        b = base64.b64encode(open(p, "rb").read()).decode()
        out.append(f"@font-face{{font-family:'{fam}';font-weight:{w};font-style:normal;"
                   f"src:url(data:font/otf;base64,{b}) format('opentype');}}")
    return "\n".join(out)


# ----------------------------------------------------------------- Phase 3
def phase3_text():
    txt = open(os.path.join(ROOT, "RESULTS.md"), encoding="utf-8").read()
    m = re.search(r"^##? [^\n]*Phase 3[^\n]*\n.*?(?=^## |^# |\Z)", txt, re.S | re.M)
    intro = ("<p>Phase 2's directions were random. Phase 3 builds them <b>from data</b>: "
             "it uses 512 practice problems (never the test set) to find the directions "
             "that best separate the model's right answers from its wrong ones.</p>"
             "<p>Same rules as before: first the <b>signal gate</b> (can the best possible "
             "dials beat the base model by 2 points?). If the gate fails, it stops there and "
             "no learners are run.</p>")
    if not m:
        return intro + ("<p class='pending'><b>Status: running now</b> on one RTX 4090. "
                        "The result will be added to RESULTS.md, whatever it shows.</p>"), \
            "In progress: no result yet."
    sec = m.group(0)
    v = re.search(r"\*\*Verdict:(.*?)\*\*", sec, re.S)
    verdict = re.sub(r"\s+", " ", v.group(1)).strip() if v else None
    if not verdict:
        raise SystemExit("RESULTS.md has a Phase 3 section but no **Verdict:** line; "
                         "write the Phase 3 card by hand in cards.py")
    return intro + f"<p class='pending'><b>Result:</b> {html.escape(verdict)}</p>", \
        "See RESULTS.md for the full Phase 3 numbers."


# ----------------------------------------------------------------- visuals
def bars(rows, vmax, unit="%", w=520, bh=34, gap=14, label_w=230, fmt=None, colors=None):
    """Horizontal bar chart in HTML. rows: (label, value, cls)."""
    out = ['<div class="bars">']
    for lab, val, cls in rows:
        pct = max(0.6, 100 * val / vmax)
        shown = fmt(val) if fmt else f"{val:g}{unit}"
        out.append(f'<div class="br"><div class="bl">{lab}</div><div class="bt">'
                   f'<div class="bf {cls}" style="width:{pct:.2f}%"></div>'
                   f'<span class="bv">{shown}</span></div></div>')
    out.append("</div>")
    return "".join(out)


def v_twoparts():
    return """<div class="duo">
<div class="tile"><div class="tk">Part 1</div><div class="tn">LastAsk</div>
<div class="tb">When can we <b>stop asking</b>?</div><div class="ts">Proves that the next answer can't change the decision.</div></div>
<div class="tile"><div class="tk">Part 2</div><div class="tn">BitCut</div>
<div class="tb">Can a model <b>learn from yes/no</b>?</div><div class="ts">Tunes a few dials from as few correct/wrong checks as possible.</div></div>
</div>"""


def v_bit():
    rows = []
    for n, lab in [(16, "start: 16 options"), (8, "after 1 answer"), (4, "after 2"), (2, "after 3"), (1, "after 4: found it")]:
        cells = "".join(f'<i class="{"on" if i < n else ""}"></i>' for i in range(16))
        rows.append(f'<div class="hv"><div class="hc">{cells}</div><div class="hlab">{lab}</div></div>')
    return '<div class="halving">' + "".join(rows) + '<div class="cap">Best case: each yes/no halves what is left.</div></div>'


def v_compare():
    r = [("Question", "When can I stop asking?", "Can a model learn from yes/no checks alone?"),
         ("What it gives", "A decision + a checkable receipt", "A small set of tuned dials (adapter)"),
         ("Tested on", "MovieLens movie ratings", "A toy world, then a real model on math"),
         ("Main result", "About half the questions, 0 wrong early stops", "Big win in the toy world; failed on the real model"),
         ("Status", "Solid, but a simple shortcut nearly ties it", "Phase 3 testing better directions")]
    body = "".join(f"<tr><th>{a}</th><td>{b}</td><td>{c}</td></tr>" for a, b, c in r)
    return f'<table class="cmp"><thead><tr><th></th><td class="h">LastAsk</td><td class="h">BitCut</td></tr></thead><tbody>{body}</tbody></table>'


def v_scorecard(p3_short):
    rows = [("ok", "LastAsk receipt", "Exact: 0 wrong early stops in 41,904 episodes per model"),
            ("ok", "LastAsk savings", "About half the questions of exact stopping alone, for about 0.2 accuracy points"),
            ("mid", "LastAsk training trick", "Simple top-8 pruning nearly ties it. No reliable win"),
            ("no", "BitCut Phase 1 (toy)", "Failed all 4 checks as written (particle collapse)"),
            ("ok", "BitCut Phase 1b (toy, re-test)", "3 of 4 passed: 23&times; to 91&times; fewer checks than GRPO and ES"),
            ("mid", "Smart question choice (P2)", "Only 1.4&times; to 2&times; over random checks. Failed the 1.5&times; bar"),
            ("no", "BitCut Phase 2 (real model)", "No signal in random directions; dials in the model: 46.2% to 1.5%"),
            ("run", "BitCut Phase 3", p3_short)]
    mark = {"ok": "&#10003;", "no": "&#10007;", "mid": "~", "run": "&hellip;"}
    body = "".join(f'<div class="sr"><span class="m {c}">{mark[c]}</span><b>{a}</b><span>{b}</span></div>' for c, a, b in rows)
    return f'<div class="score">{body}</div>'


def v_movies():
    cells = "".join('<i>?</i>' for _ in range(16))
    return f"""<div class="movies"><div class="mg">{cells}</div>
<div class="arrow">&rarr;</div><div class="mt"><div class="mtk">Target movie</div><div class="mtq">Recommend?</div><div class="mta">YES / NO</div></div></div>
<div class="cap">16 movies you rated, answers hidden. Each "?" costs one question.</div>"""


def v_receipt():
    def line(lo, hi, c, lab, verdict, cls):
        x0, x1 = 40 + lo * 22, 40 + hi * 22
        xc = 40 + c * 22
        return f"""<div class="rl"><svg viewBox="0 0 520 96" width="520" height="96">
<line x1="20" y1="50" x2="500" y2="50" class="ax"/>
<line x1="260" y1="26" x2="260" y2="74" class="zero"/><text x="260" y="92" class="zt">0</text>
<rect x="{x0}" y="38" width="{x1 - x0}" height="24" rx="12" class="iv {cls}"/>
<circle cx="{xc}" cy="50" r="7" class="dot"/>
<text x="{x0}" y="28" class="lt">C&minus;R</text><text x="{x1}" y="28" class="lt" text-anchor="end">C+R</text>
</svg><div class="rv {cls}">{verdict}</div><div class="rlab">{lab}</div></div>"""
    return ('<div class="rcp">' +
            line(11.2, 19.6, 15.4, "Whole range is above 0", "STOP: YES", "y") +
            line(5.5, 15.5, 10.5, "Range crosses 0", "KEEP ASKING", "k") +
            '<div class="cap">The bar is every score still possible. Once it sits on one side of 0, stop.</div></div>')


def v_example():
    rows = [("Q2", "8", "asked: YES", "&minus;1 + 8 = 7", "a"),
            ("Q3", "&minus;3", "not asked", "could move &plusmn;3", ""),
            ("Q1", "2", "not asked", "could move &plusmn;2", ""),
            ("Q4", "1", "not asked", "could move &plusmn;1", "")]
    body = "".join(f'<tr class="{c}"><td>{a}</td><td>{b}</td><td>{d}</td><td>{e}</td></tr>' for a, b, d, e, c in rows)
    return f"""<table class="ex"><thead><tr><td>Question</td><td>Weight</td><td>Status</td><td>Effect</td></tr></thead><tbody>{body}</tbody></table>
<div class="exsum"><div><span>Score so far</span><b>7</b></div><div><span>Most the rest can move</span><b>6</b></div><div class="g"><span>Worst case</span><b>7 &minus; 6 = 1 &ge; 0</b></div></div>"""


def v_order():
    return bars([("Random order", 4.69, "n"), ("Biggest weight first", 2.81, "hot"),
                 ("Knowing answers ahead (impossible)", 1.85, "ghost")], 16, unit="",
                fmt=lambda v: f"{v:.2f} questions") + '<div class="cap">MovieLens 1M, LastAsk &lambda; = 0.1, out of 16 possible questions.</div>'


def v_lastask_results():
    rows = [("Read all 16 answers", "16", "72.09%", "16", "68.34%", ""),
            ("Same model, exact stop", "5.08", "72.09%", "6.21", "68.34%", ""),
            ("Keep top-8 weights, exact stop", "2.62", "71.84%", "3.02", "67.58%", ""),
            ("<b>LastAsk &lambda; = 0.1</b>, exact stop", "<b>2.81</b>", "<b>71.89%</b>", "<b>3.09</b>", "<b>68.17%</b>", "hl")]
    body = "".join(f'<tr class="{c}"><td>{a}</td><td>{b}</td><td>{d}</td><td>{e}</td><td>{f}</td></tr>'.replace("<b>","").replace("</b>","") for a, b, d, e, f, c in rows)
    return f"""<div class="lr"><div class="lrs">
<div class="big"><b>2.81</b><span>questions instead of 16</span></div>
<div class="big"><b>44.8%</b><span>fewer than exact stopping alone (MovieLens 1M; 50.3% on 100K)</span></div>
<div class="big"><b>&minus;0.21</b><span>accuracy points (&minus;0.18 on 100K)</span></div></div>
<table class="res"><thead><tr><td></td><td colspan="2" class="h">MovieLens 1M</td><td colspan="2" class="h">MovieLens 100K</td></tr>
<tr class="sub"><td>Method</td><td>Questions</td><td>Accuracy</td><td>Questions</td><td>Accuracy</td></tr></thead><tbody>{body}</tbody></table></div>"""


def v_exact():
    return """<div class="ex2"><div class="big ok"><b>0</b><span>early answers that differed from the full answer, out of 41,904 per model</span></div>
<div class="big no"><b>6.20%</b><span>disagreement if you just stop the ordinary model after 8 votes (100K; 3.73% on 1M)</span></div></div>"""


def v_loop():
    steps = [("1", "Keep 1,024 guesses", "Each guess is one possible setting of the K dials."),
             ("2", "Pick the best check", "Find the (question, answer) pair the guesses disagree about most."),
             ("3", "Ask the verifier", "One yes/no: is this answer correct?"),
             ("4", "Update", "Guesses that predicted wrong lose weight (Bayes rule). Refresh when few survive."),
             ("5", "Stop or repeat", "Stop when no check is worth 0.01 bits. Use the average guess.")]
    tiles = "".join(f'<div class="ls"><div class="lsn">{n}</div><div class="lst">{t}</div><div class="lsb">{b}</div></div>' for n, t, b in steps)
    return f'<div class="loopw"><div class="loop">{tiles}</div><div class="lback">&#8634; repeat steps 2 to 4 until the stop rule fires</div></div>'


def v_pchecks():
    p = [("P1", "Main claim", "BitCut needs far fewer checks than tuned GRPO and ES to hit the target."),
         ("P2", "Smart questions", "Choosing checks smartly beats random checks by at least 1.5&times;."),
         ("P3", "Controls", "Nothing learns on the no-rule world, and the placebo doesn't improve."),
         ("P4", "Amplification", "Each bit paid for predicts more than one bit about new questions.")]
    return '<div class="pc">' + "".join(f'<div class="pt"><div class="ptk">{a}</div><div class="ptn">{b}</div><div class="ptb">{c}</div></div>' for a, b, c in p) + "</div>"


def v_p1b():
    data = [("K = 8", [("BitCut", 45), ("Passive Bayes", 91), ("GRPO (tuned)", 4096), ("ES (tuned)", None)]),
            ("K = 16", [("BitCut", 91), ("Passive Bayes", 128), ("GRPO (tuned)", None), ("ES (tuned)", None)]),
            ("K = 32", [("BitCut", 181), ("Passive Bayes", 256), ("GRPO (tuned)", None), ("ES (tuned)", None)])]
    import math
    lo, hi = math.log2(16), math.log2(4096)
    cls = {"BitCut": "hot", "Passive Bayes": "n2", "GRPO (tuned)": "n", "ES (tuned)": "n"}
    out = ['<div class="p1b">']
    for k, rows in data:
        out.append(f'<div class="kg"><div class="kl">{k}</div>')
        for name, v in rows:
            if v is None:
                out.append(f'<div class="br s"><div class="bl">{name}</div><div class="bt"><div class="bf nr" style="width:100%"></div><span class="bv in">not reached in 4,096</span></div></div>')
            else:
                pct = 100 * (math.log2(v) - lo + 0.35) / (hi - lo + 0.35)
                out.append(f'<div class="br s"><div class="bl">{name}</div><div class="bt"><div class="bf {cls[name]}" style="width:{pct:.1f}%"></div><span class="bv">{v:,}</span></div></div>')
        out.append("</div>")
    out.append('<div class="cap">Median checks to reach 90% on new test seeds (log scale). GRPO at K = 8: 3 of 5 seeds reached it.</div></div>')
    return "".join(out)


def v_ceiling():
    return bars([("One random answer", 35.5, "n"), ("Model's own first try (greedy)", 46.2, "n"),
                 ("Model picks its most confident of 8", 47.9, "dark"),
                 ("Best possible dials, K = 8 (all labels)", 47.8, "no"),
                 ("Best possible dials, K = 32 (all labels)", 47.3, "no"),
                 ("At least one of the 8 is right", 71.3, "ghost")], 80) + \
        '<div class="cap">GSM8K test set, 1,319 problems. The "best possible dials" bars needed to beat 47.9% by 2 points.</div>'


def v_p2learners():
    rows = [("Do nothing (model's own pick)", "47.9%", "47.9%", "base"),
            ("BitCut", "41.4%", "37.2%", "hl"),
            ("Passive Bayes", "44.7%", "43.7%", ""),
            ("GRPO, tuned", "44.5%", "44.4%", ""),
            ("ES, tuned", "45.6%", "42.7%", ""),
            ("Placebo (shuffled rewards)", "42.5%", "43.1%", "")]
    body = "".join(f'<tr class="{c}"><td>{a}</td><td class="{"" if c == "base" else "neg"}">{b}</td><td class="{"" if c == "base" else "neg"}">{d}</td></tr>' for a, b, d, c in rows)
    return f"""<div class="p2l"><table class="res wide"><thead><tr class="sub"><td>Final pick accuracy (median of 5 seeds)</td><td>K = 8</td><td>K = 32</td></tr></thead><tbody>{body}</tbody></table>
<div class="side"><p>Every learner finished <b>below</b> the untouched model.</p><p>With no real signal, each update just fits noise.</p><p>BitCut stopped early (347 and 1,715 checks), confident but wrong.</p></div></div>"""


def v_transfer():
    return bars([("Base model (no dials)", 46.2, "dark"), ("All-labels dials", 35.6, "n"),
                 ("BitCut dials, half size", 2.2, "no"), ("BitCut dials, as learned", 1.5, "no"),
                 ("BitCut dials, double size", 1.3, "no")], 50) + \
        '<div class="cap">Greedy accuracy on all 1,319 GSM8K test problems.</div>'


def v_repo():
    r = [("lastask.py, demo.py, study.py", "LastAsk: receipt checker, demo, MovieLens study"),
         ("bitcut/", "BitCut learners, baselines, toy world (NumPy)"),
         ("phase2/", "GPU side: Qwen sampling, features, transfer test"),
         ("results/", "Raw and summary results for every phase"),
         ("PREREGISTRATION.md", "Pass/fail rules, written before each run"),
         ("RESULTS.md", "Every result, including every failure"),
         ("paper/, docs/", "The paper and the GitHub Pages site"),
         ("deck/, flashcards/", "The slide deck and these flashcards")]
    return '<table class="repo">' + "".join(f"<tr><td><code>{a}</code></td><td>{b}</td></tr>" for a, b in r) + "</table>"


def v_glossary():
    g = [("Bit", "The most information one yes/no answer can carry."),
         ("Receipt", "LastAsk's checkable proof that more answers can't change the decision."),
         ("Weight", "How many points one answer adds or takes away."),
         ("&lambda; (lambda)", "The knob for how hard training pushes for early decisions."),
         ("Verifier", "Whatever says correct/wrong: a person, a checker, a test."),
         ("Adapter (K dials)", "A tiny add-on that nudges a frozen model."),
         ("Particles", "BitCut's 1,024 guesses about the dial settings."),
         ("GRPO / ES", "Standard trial-and-error training methods used as baselines."),
         ("Placebo", "A learner given shuffled rewards. It should learn nothing."),
         ("Pre-registration", "Writing the pass/fail rules before running the test.")]
    return '<div class="gl">' + "".join(f'<div class="gi"><b>{a}</b><span>{b}</span></div>' for a, b in g) + "</div>"


def v_summary():
    return """<div class="sum">
<div class="sc ok"><div class="sh">Worked</div><ul><li>LastAsk's receipt is exact and cheap to check</li><li>About half the questions on movie ratings</li><li>BitCut: 23&times; to 91&times; fewer checks in the toy world</li><li>Every control and placebo behaved</li></ul></div>
<div class="sc no"><div class="sh">Didn't work</div><ul><li>Simple top-8 pruning nearly ties LastAsk</li><li>Smart question choice: only 1.4&times; to 2&times;</li><li>Real model: random directions held no signal</li><li>BitCut's dials broke the model (46.2% to 1.5%)</li></ul></div>
<div class="sc mid"><div class="sh">Open</div><ul><li>Find directions that carry signal (Phase 3)</li><li>Add a size guard to BitCut</li><li>Test LastAsk on people comparing AI answers</li></ul></div>
</div><div class="sumline">Honest research: rules set first, every number checkable, failures shown in full.</div>"""


def build():
    p3_html, p3_short = phase3_text()
    V = {"twoparts": v_twoparts, "bit": v_bit, "compare": v_compare,
         "scorecard": lambda: v_scorecard(p3_short), "movies": v_movies, "receipt": v_receipt,
         "example": v_example, "order": v_order, "lastask_results": v_lastask_results,
         "exact": v_exact, "loop": v_loop, "pchecks": v_pchecks, "p1b": v_p1b,
         "ceiling": v_ceiling, "p2learners": v_p2learners, "transfer": v_transfer,
         "repo": v_repo, "glossary": v_glossary, "summary": v_summary}
    n = len(CARDS)
    secs = []
    for i, c in enumerate(CARDS, 1):
        if not secs or secs[-1][0] != c["sec"]:
            secs.append([c["sec"], i, i])
        secs[-1][2] = i
    pages = []
    toc = "".join(f'<div class="ti"><span class="tnum">{a:02d}&ndash;{b:02d}</span><span class="tname">{s}</span></div>' for s, a, b in secs)
    pages.append(f"""<section class="card cover"><div class="cv-k">Flashcards &middot; {n} cards</div>
<h1>LastAsk <span>&amp;</span> BitCut</h1><div class="cv-s">How little feedback does an AI model need?<br>Everything about the project, in plain words.</div>
<div class="cv-how"><b>How to use:</b> read the question, guess the answer, then read on. One idea per card.</div>
<div class="toc">{toc}</div>
<div class="cv-f">A. Adarsh Jagannath &middot; github.com/AdarshJ173/lastask &middot; December 2026</div></section>""")
    for i, c in enumerate(CARDS, 1):
        a = c["a"]
        take = c["t"]
        if a == "PHASE3":
            a, take = p3_html, p3_short
        v = V[c["v"]]() if c["v"] else ""
        if a and v:
            main = f'<div class="main two"><div class="txt">{a}</div><div class="vis">{v}</div></div>'
        elif v:
            main = f'<div class="main full"><div class="vis">{v}</div></div>'
        else:
            main = f'<div class="main one"><div class="txt">{a}</div></div>'
        tk = f'<div class="take"><i></i>{take}</div>' if take else '<div class="take empty"></div>'
        pages.append(f"""<section class="card"><div class="top"><span class="sec">{c["sec"]}</span><span class="num">{i:02d} / {n}</span></div>
<h2>{c["q"]}</h2>{main}{tk}</section>""")
    css = open(os.path.join(HERE, "style.css"), encoding="utf-8").read()
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>LastAsk &amp; BitCut flashcards</title>
<style>{font_css()}
{css}</style></head><body>{''.join(pages)}</body></html>"""
    out = os.path.join(HERE, "flashcards.html")
    open(out, "w", encoding="utf-8").write(doc)
    print(f"wrote {out}: {n} cards + cover; phase 3: {p3_short}")


if __name__ == "__main__":
    build()
