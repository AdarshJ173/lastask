"""Build deck/index.html: one standalone 16:9 slide deck (HTML, CSS, JS, no network).

Every chart number is read from the committed results files at build time:
  results/report_1b.txt, results/runs.csv, results/runs_1b.csv (BitCut)
LastAsk numbers are the README results table (summary-*.csv).
Phase 2 numbers are read from results/phase2/report.txt and transfer.json if
they exist, else the Phase 2 slide says the run is still going.

Fonts: Inter and Inter Display (SIL OFL 1.1) are subset and inlined as WOFF2
when fontTools + brotli and the system Inter fonts are available; otherwise
the deck falls back to system sans-serif fonts.

    python deck/build_deck.py
"""
import base64, csv, io, math, re, statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "deck"

C = dict(terra="#B8461F", terra_deep="#9C3814", clay="#D99368", slate="#3C6382", sage="#6E8A5C",
         stone="#A1978A", ink="#191612", ink2="#4F483F", ink3="#857C70", line="#D8CEBE",
         good="#2D7044", bad="#A6301C", amber="#8F620E", good_s="#DDEBDD", bad_s="#F4DCD3", amber_s="#F5E8C8")


def fmt(n):
    return f"{n:,}"


# ---------- data ----------
def medians(path, kind, K, learner):
    d = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["kind"] == kind and r["K"] == str(K) and r["learner"] == learner:
                d[int(r["checkpoint"])].append(float(r["greedy"]) * 100)
    return [(c, st.median(v)) for c, v in sorted(d.items())]


def report_1b():
    txt = (ROOT / "results/report_1b.txt").read_text()
    calls = {}
    for line in txt.splitlines():
        m = re.match(r"\| compressible K=(\d+) \| (.+) \|$", line)
        if m and "%" not in line and int(m.group(1)) not in calls:
            cells = [c.strip() for c in m.group(2).split("|")]
            vals = []
            for c in cells:
                n = re.match(r"(\d+) \((\d)/5\)", c)
                vals.append(int(n.group(1)) if n else None)
            calls[int(m.group(1))] = dict(zip(["bitcut", "passive", "grpo_sub", "grpo_full", "es_sub", "placebo"], vals))
    ratios = {int(k): float(v) for k, v in re.findall(r"K=(\d+): vs grpo_sub ([\d.]+)x", txt)}
    return calls, ratios


# ---------- svg helpers ----------
def t(x, y, s, size=20, fill=C["ink2"], anchor="start", weight=500, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'


def receipt_svg():
    W, H = 660, 430
    x0, x1, lo, hi = 40, 620, -14, 14
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    rows = [(7, 6, "Stop: yes, proven", C["good"], C["good_s"], "C = 7, R = 6 (the example)"),
            (-6, 4, "Stop: no, proven", C["bad"], C["bad_s"], "C = −6, R = 4"),
            (2, 6, "Keep asking", C["amber"], C["amber_s"], "C = 2, R = 6: still crosses zero")]
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Three number lines: the range of possible final scores lies right of zero (proven yes), left of zero (proven no), or across zero (keep asking)">']
    zx = X(0)
    o.append(f'<line x1="{zx}" y1="18" x2="{zx}" y2="{H-36}" stroke="{C["ink"]}" stroke-width="2" stroke-dasharray="4 5"/>')
    o.append(t(zx, H - 10, "0", 18, C["ink"], "middle", 600))
    for i, (c, r, lab, col, soft, cap) in enumerate(rows):
        y = 70 + i * 128
        o.append(t(x0, y - 30, cap, 19, C["ink3"], "start", 500))
        o.append(t(x1, y - 30, lab, 19, col, "end", 700))
        o.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{C["line"]}" stroke-width="2"/>')
        a, b = X(c - r), X(c + r)
        o.append(f'<rect class="grow-x" data-i="{i}" x="{a:.1f}" y="{y-15}" width="{b-a:.1f}" height="30" rx="15" fill="{soft}" stroke="{col}" stroke-width="2"/>')
        o.append(f'<circle cx="{X(c):.1f}" cy="{y}" r="8" fill="{col}"/>')
        o.append(t(a, y + 42, f"{c-r:+d}".replace("-", "−"), 17, C["ink3"], "middle"))
        o.append(t(b, y + 42, f"{c+r:+d}".replace("-", "−"), 17, C["ink3"], "middle"))
    o.append("</svg>")
    return "".join(o)


def lastask_bars():
    rows = [("Read all 16 answers", 16, "72.09%", False),
            ("Same network, exact stop", 5.08, "72.09%", False),
            ("Keep 8 largest weights, exact stop", 2.62, "71.84%", False),
            ("LastAsk λ = 0.1, exact stop", 2.81, "71.89%", True),
            ("LastAsk λ = 0.3, exact stop", 1.57, "71.70%", True),
            ("Population prior, no questions", 0, "69.85%", False)]
    o = ['<div class="hb rv" role="img" aria-label="Mean questions asked out of 16 on MovieLens 1M, with accuracy">',
         '<span></span><span class="hd">Mean questions asked (of 16)</span><span class="hd" style="text-align:right">Accuracy</span>']
    for i, (lab, v, acc, hi) in enumerate(rows):
        w = v / 16 * 100
        out = v < 2.2
        val = f"{v:.2f}".rstrip("0").rstrip(".") if v not in (16, 0) else str(int(v))
        bar_cls = "bar" + (" hi" if hi else "") + (" out" if out else "")
        inner = f'<span>{val}</span>'
        o.append(f'<span class="lbl{" hi" if hi else ""}">{lab}</span>'
                 f'<div class="track" style="--w:{w:.2f}%"><div class="{bar_cls} grow-x" data-i="{i}" style="width:{max(w,0.4):.2f}%">{inner}</div></div>'
                 f'<span class="acc">{acc}</span>')
    o.append('<span></span><div class="axis"><span>0</span><span>4</span><span>8</span><span>12</span><span>16</span></div><span></span></div>')
    return "".join(o)


def calls_svg(calls, ratios):
    W, H = 1376, 476
    x0, x1, yb, yt = 110, W - 20, 400, 48
    Y = lambda v: yb - (math.log2(v) - 4) / 8 * (yb - yt)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Grouped bar chart, log scale: median verifier calls to 90% accuracy for BitCut, passive Bayes, tuned GRPO and tuned ES at K = 8, 16 and 32">',
         '<defs><pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="#EEE7DB"/><line x1="0" y1="0" x2="0" y2="8" stroke="#B9AFA2" stroke-width="3"/></pattern></defs>']
    for v in (16, 64, 256, 1024, 4096):
        y = Y(v)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{C["line"]}" stroke-width="1" {"" if v==16 else "stroke-dasharray=\"2 6\""}/>')
        o.append(t(x0 - 16, y + 6, fmt(v), 18, C["ink3"], "end"))
    series = [("bitcut", C["terra"]), ("passive", C["clay"]), ("grpo_sub", C["slate"]), ("es_sub", C["sage"])]
    Ks = [8, 16, 32]
    gw = (x1 - x0) / len(Ks)
    bw, gap = 84, 18
    k = 0
    for gi, K in enumerate(Ks):
        cx = x0 + gw * (gi + .5)
        start = cx - (4 * bw + 3 * gap) / 2
        for si, (name, col) in enumerate(series):
            v = calls[K][name]
            x = start + si * (bw + gap)
            if v is None:
                y = Y(4096)
                o.append(f'<rect class="grow-y" data-i="{k}" x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{yb-y:.1f}" fill="url(#hatch)" stroke="#B9AFA2" stroke-width="1.5" rx="4"/>')
                o.append(t(x + bw / 2, y + 30, "not", 16, C["ink2"], "middle", 600, 'class="fade"'))
                o.append(t(x + bw / 2, y + 50, "reached", 16, C["ink2"], "middle", 600, 'class="fade"'))
            else:
                y = Y(v)
                o.append(f'<rect class="grow-y" data-i="{k}" x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{yb-y:.1f}" fill="{col}" rx="4"/>')
                o.append(t(x + bw / 2, y - 10, fmt(v), 21, C["ink"] if name != "bitcut" else C["terra_deep"], "middle", 700, 'class="fade"'))
            k += 1
        o.append(t(cx, yb + 38, f"K = {K}", 24, C["ink"], "middle", 600))
        o.append(t(cx, yb + 64, f"BitCut: {ratios[K]:.0f}× fewer than GRPO / ES", 19, C["terra_deep"], "middle", 600))
    o.append("</svg>")
    return "".join(o)


def line_svg(series, W=1376, H=500, xmax=4096, labels=None, target=90, callout=None, aria="", rpad=240):
    x0, x1, yt, yb = 90, W - rpad, 18, H - 56
    X = lambda c: x0 + (math.log2(c) - 4) / (math.log2(xmax) - 4) * (x1 - x0)
    Y = lambda a: yb - a / 100 * (yb - yt)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{aria}">']
    for a in (0, 25, 50, 75, 100):
        o.append(f'<line x1="{x0}" y1="{Y(a):.1f}" x2="{x1}" y2="{Y(a):.1f}" stroke="{C["line"]}" stroke-width="1" {"" if a==0 else "stroke-dasharray=\"2 6\""}/>')
        o.append(t(x0 - 14, Y(a) + 6, f"{a}%", 18, C["ink3"], "end"))
    c = 16
    while c <= xmax:
        o.append(t(X(c), yb + 30, fmt(c), 18, C["ink3"], "middle"))
        c *= 4
    o.append(t((x0 + x1) / 2, yb + 54, "verifier calls (log scale)", 18, C["ink3"], "middle"))
    if target:
        o.append(f'<line x1="{x0}" y1="{Y(target):.1f}" x2="{x1}" y2="{Y(target):.1f}" stroke="{C["ink"]}" stroke-width="1.5" stroke-dasharray="7 6"/>')
        o.append(t(x0 + 8, Y(target) - 10, f"{target}% target", 18, C["ink"], "start", 600))
    for i, (name, pts, col, width, dash, lab, dy) in enumerate(series):
        d = "M" + " L".join(f"{X(c):.1f},{Y(a):.1f}" for c, a in pts)
        o.append(f'<path class="draw" data-i="{i}" pathLength="1" d="{d}" fill="none" stroke="{col}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {f"stroke-dasharray=\"{dash}\"" if dash else ""}/>')
        lc, la = pts[-1]
        o.append(f'<circle class="fade" cx="{X(lc):.1f}" cy="{Y(la):.1f}" r="{width+1.5}" fill="{col}"/>')
        o.append(t(X(lc) + 14, Y(la) + 6 + dy, lab, 20, col, "start", 650, 'class="fade"'))
    if callout:
        cc, ca, text, col = callout
        cx, cy = X(cc), Y(ca)
        o.append(f'<g class="fade"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="none" stroke="{col}" stroke-width="3"/>'
                 f'<line x1="{cx:.1f}" y1="{cy+12:.1f}" x2="{cx+60:.1f}" y2="{cy+70:.1f}" stroke="{col}" stroke-width="2"/>'
                 + t(cx + 66, cy + 80, text, 21, col, "start", 700) + "</g>")
    o.append("</svg>")
    return "".join(o)


def crossing(pts, target=90):
    for c, a in pts:
        if a >= target:
            return c, a
    return None


def title_art():
    """Illustrative receipt: weights 6, 4, 3, 2, 1 read largest first, votes +, -, +."""
    W, H = 470, 400
    lo, hi, x0, x1 = -17, 17, 20, 450
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    rows = [(0, 16, "nothing read"), (6, 10, "read the 6: yes"), (2, 6, "read the 4: no"), (5, 3, "read the 3: yes")]
    o = [f'<svg class="rv" style="position:absolute;right:112px;top:150px" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Illustration: each answer read narrows the range of possible final scores until it no longer crosses zero">']
    zx = X(0)
    o.append(f'<line x1="{zx}" y1="6" x2="{zx}" y2="{H-58}" stroke="{C["ink"]}" stroke-width="1.5" stroke-dasharray="3 5"/>')
    for i, (c, r, lab) in enumerate(rows):
        y = 34 + i * 82
        last = i == len(rows) - 1
        col, soft = (C["good"], C["good_s"]) if last else (C["ink3"], "#EDE6DA")
        a, b = X(c - r), X(c + r)
        o.append(t(x0, y - 14, lab, 17, C["good"] if last else C["ink3"], "start", 600 if last else 500))
        o.append(f'<rect class="grow-x" data-i="{i}" x="{a:.1f}" y="{y}" width="{b-a:.1f}" height="22" rx="11" fill="{soft}" stroke="{col}" stroke-width="1.5"/>')
        o.append(f'<circle cx="{X(c):.1f}" cy="{y+11}" r="5" fill="{col}"/>')
    o.append(t(x0, H - 26, "Range of possible final scores. Once it clears zero,", 16, C["ink3"]))
    o.append(t(x0, H - 6, "stop: two answers never needed.", 16, C["ink3"]))
    o.append("</svg>")
    return "".join(o)


# ---------- phase 2 ----------
SPEC = """<dl class="spec rv">
  <dt>Model</dt><dd>Qwen2.5-0.5B-Instruct, frozen</dd>
  <dt>Task</dt><dd>GSM8K grade-school maths; verifier checks the final boxed number</dd>
  <dt>Answers</dt><dd>8 sampled per question; the policy picks one</dd>
  <dt>Adapter</dt><dd><span class="k">K</span> = 8 and 32 directions on every MLP layer</dd>
  <dt>Held out</dt><dd>All 1,319 GSM8K test questions</dd>
</dl>"""
CRIT = """<ul class="p2crit rv" style="margin-top:26px">
  <li><b>P1</b> ≥ 5× fewer calls than the better of tuned GRPO and ES</li>
  <li><b>P2</b> ≥ 1.5× fewer calls than passive Bayes</li>
  <li><b>P3</b> placebo gains at most 0.5 points</li>
  <li><b>T</b> adapter loaded into the real model beats base greedy (McNemar p &lt; 0.05)</li>
</ul>"""


def phase2_block():
    rep = ROOT / "results/phase2/report.txt"
    tr = ROOT / "results/phase2/transfer.json"
    if rep.exists() and tr.exists():
        import json
        body = rep.read_text()
        gate = {int(k): (float(b), float(o)) for k, b, o in
                re.findall(r"K=(\d+): base pick ([\d.]+), oracle ([\d.]+)", body)}
        p3 = [float(x) for x in re.findall(r"P3 placebo median change ([-\d.]+)", body)]
        p4 = [float(x) for x in re.findall(r"P4 bitcut amplification ([-\d.]+)", body)]
        t = json.loads(tr.read_text())
        b, bc, orc = t["base"], t["bitcut_a1"], t["oracle"]
        pct = lambda v: f"{100 * v:.1f}%"
        return f"""<div class="ver">
    <div class="card f rv"><span class="chip fail">Fail</span><h4>Gate · Is there signal?</h4><p>An adapter fit on all 32,768 labels re-ranked answers at {pct(gate[8][1])} (<span class="k">K</span> = 8) and {pct(gate[32][1])} (<span class="k">K</span> = 32). Doing nothing scored {pct(gate[8][0])}. P1 and P2: no signal to learn.</p></div>
    <div class="card rv"><span class="chip pass">Pass</span><h4>P3 · Placebo learns nothing</h4><p>Median change {f"{100 * p3[0]:.1f}".replace("-", "−")} and {f"{100 * p3[1]:.1f}".replace("-", "−")} points. Every learner, BitCut included, ended below the base model.</p></div>
    <div class="card f rv"><span class="chip fail">Fail</span><h4>P4 · Bits amplify</h4><p>Amplification {f"{p4[0]:.2f}".replace("-", "−")} and {f"{p4[1]:.2f}".replace("-", "−")}. Fitting noise made the model worse, BitCut most of all.</p></div>
    <div class="card f rv"><span class="chip fail">Fail</span><h4>T · Adapter in the real model</h4><p>Greedy GSM8K fell from {pct(b["acc"])} to {pct(bc["acc"])} ({bc["gained"]} gained, {bc["lost"]} lost of {fmt(b["n"])}). Even the all-label adapter cost {100 * (b["acc"] - orc["acc"]):.1f} points.</p></div>
  </div>
  <p class="kicker rv" style="margin-top:26px;font-size:25px">Qwen2.5-0.5B-Instruct, 8 answers per GSM8K problem, adapter on random MLP directions. The toy-world win needs a subspace that <em>holds a better model</em>; a random one did not.</p>"""
    return (f'<div class="p2"><div>{SPEC}{CRIT}</div>'
            '<div class="pending rv"><span class="chip run">Running now</span>'
            '<h4>Results land on this slide when the run finishes.</h4>'
            '<p>Same learners, same code as the toy re-test, pass/fail rules committed before the first GPU job. Whatever it shows goes here, including a fail.</p></div></div>')


# ---------- fonts ----------
FONTS = [("Inter Display", 600, "normal", "InterDisplay-SemiBold.otf"),
         ("Inter", 400, "normal", "Inter-Regular.otf"),
         ("Inter", 500, "normal", "Inter-Medium.otf"),
         ("Inter", 600, "normal", "Inter-SemiBold.otf"),
         ("Inter", 700, "normal", "Inter-Bold.otf")]
FONT_DIR = Path("/usr/share/fonts/opentype/inter")


def font_css(text):
    try:
        from fontTools import subset
        from fontTools.ttLib import TTFont
    except ImportError:
        return "/* fontTools missing: system fonts */"
    if not FONT_DIR.exists():
        return "/* Inter not installed: system fonts */"
    uni = sorted(set(ord(ch) for ch in text) | set(range(0x20, 0x7F)) | {0x2212, 0x2192, 0x2190, 0x2193, 0x00D7, 0x2265, 0x2264, 0x03BB, 0x00B7, 0x2019, 0x201C, 0x201D, 0x2026, 0x00A0})
    css = ["/* Inter and Inter Display by Rasmus Andersson, SIL Open Font License 1.1, subset and inlined */"]
    for fam, w, style, fn in FONTS:
        opts = subset.Options()
        opts.flavor = "woff2"
        opts.layout_features = ["*"]
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        f = TTFont(FONT_DIR / fn)
        s = subset.Subsetter(opts)
        s.populate(unicodes=uni)
        s.subset(f)
        buf = io.BytesIO()
        f.flavor = "woff2"
        f.save(buf)
        b64 = base64.b64encode(buf.getvalue()).decode()
        css.append(f'@font-face{{font-family:"{fam}";font-weight:{w};font-style:{style};font-display:block;src:url(data:font/woff2;base64,{b64}) format("woff2")}}')
    return "\n".join(css)


def main():
    calls, ratios = report_1b()
    k16 = {L: medians(ROOT / "results/runs_1b.csv", "compressible", 16, L)
           for L in ("bitcut", "passive", "grpo_sub", "es_sub", "placebo")}
    bc_cross = crossing(k16["bitcut"])
    assert bc_cross and bc_cross[0] == calls[16]["bitcut"], (bc_cross, calls[16])
    curve = line_svg([
        ("placebo", k16["placebo"], C["stone"], 2.5, "3 7", "Placebo", 0),
        ("es", k16["es_sub"], C["sage"], 3.5, None, f"ES, tuned · {k16['es_sub'][-1][1]:.1f}%", 0),
        ("grpo", k16["grpo_sub"], C["slate"], 3.5, None, f"GRPO, tuned · {k16['grpo_sub'][-1][1]:.1f}%", 0),
        ("passive", k16["passive"], C["clay"], 4, None, "Passive Bayes", 16),
        ("bitcut", k16["bitcut"], C["terra"], 5.5, None, "BitCut", -12),
    ], callout=(bc_cross[0], bc_cross[1], f"{bc_cross[0]} checks", C["terra_deep"]),
        aria="Line chart: median held-out accuracy versus verifier calls at K = 16. BitCut crosses 90% at 91 calls; tuned GRPO ends at 85.6% and tuned ES at 76.6% after 4,096 calls.")
    r1 = medians(ROOT / "results/runs.csv", "compressible", 32, "bitcut")
    r1b = medians(ROOT / "results/runs_1b.csv", "compressible", 32, "bitcut")
    c1b = crossing(r1b)
    collapse = line_svg([
        ("run1", r1, C["stone"], 4.5, None, f"Run 1 · 256 guesses · {r1[-1][1]:.1f}%", 0),
        ("retest", r1b, C["terra"], 5.5, None, "Re-test · 1,024 guesses", 0),
    ], W=900, H=520, rpad=300, callout=(c1b[0], c1b[1], f"{c1b[0]} checks", C["terra_deep"]),
        aria=f"Line chart at K = 32: run 1 with 256 particles stalls at {r1[-1][1]:.1f}%; the re-test with 1,024 particles reaches 90% at {c1b[0]} calls.")
    html = (DECK / "template.html").read_text()
    html = (html.replace("<!--RECEIPT_SVG-->", receipt_svg())
                .replace("<!--LASTASK_BARS-->", lastask_bars())
                .replace("<!--CALLS_SVG-->", calls_svg(calls, ratios))
                .replace("<!--CURVE_SVG-->", curve)
                .replace("<!--COLLAPSE_SVG-->", collapse)
                .replace("<!--PHASE2-->", phase2_block())
                .replace("<!--TITLE_ART-->", title_art()))
    visible = re.sub(r"<[^>]+>", " ", html)
    html = html.replace("/*FONTS*/", font_css(visible))
    (DECK / "index.html").write_text(html)
    print("wrote", DECK / "index.html", f"{len(html)/1024:.0f} KB")


if __name__ == "__main__":
    main()
