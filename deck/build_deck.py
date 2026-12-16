"""Build deck/index.html: a 10-slide standalone 16:9 deck (HTML, CSS, JS, no network).

Every number on a slide is read from committed files at build time:
  README.md results table (LastAsk), results/report_1b.txt, results/runs.csv,
  results/runs_1b.csv (BitCut toy world), results/phase2/report.txt and
  results/phase2/transfer.json (Phase 2), RESULTS.md (label count),
  results/report_4.txt (Phase 4), results/phase3/report.txt (Phase 3),
  video/README.md (video length), docs/index.html (Hugging Face model figure).
The script asserts each LastAsk figure appears in README.md.

Fonts: Inter and Inter Display (SIL OFL 1.1), subset and inlined as WOFF2 when
fontTools and the system Inter fonts are available; else system sans-serif.

    python deck/build_deck.py
"""
import base64, csv, io, json, math, re, statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "deck"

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


def crossing(pts, target=90):
    for c, a in pts:
        if a >= target:
            return c, a
    return None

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
        opts.layout_features = ["kern", "liga", "tnum", "cv11", "calt", "case", "ccmp", "locl"]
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


def lastask():
    readme = (ROOT / "README.md").read_text()
    row = lambda label: re.search(r"\| " + re.escape(label) + r" \| [^|]+\| [^|]+\| ([\d.]+) \| ([\d.]+)% \|", readme).groups()
    q, acc = row("LastAsk λ = 0.1, exact stop")
    _, all_acc = row("Ordinary network, read all")
    t8q, t8acc = row("Keep 8 largest weights, exact stop")
    n = re.search(r"([\d,]+) MovieLens 1M episodes", readme).group(1)
    return dict(LA_Q=q, LA_ACC=acc, ALL_ACC=all_acc, TOP8_Q=t8q, TOP8_ACC=t8acc, LA_N=n)


def phase2():
    rep = (ROOT / "results/phase2/report.txt").read_text()
    k8 = re.search(r"K=8: base pick ([\d.]+), oracle ([\d.]+)", rep)
    verdict = re.search(r"K=8:.*?gate (\w+), P1 (\w+), P2 (\w+), P3 (\w+), P4 (\w+)", rep, re.S).groups()
    tr = json.loads((ROOT / "results/phase2/transfer.json").read_text())
    bc = [v["acc"] for k, v in tr.items() if k.startswith("bitcut")]
    labels = re.search(r"all\*\* ([\d,]+) labels", (ROOT / "RESULTS.md").read_text()).group(1)
    chips = []
    for name, v in zip(["Signal gate", "P1", "P2", "P3", "P4"], verdict):
        ok = v == "PASS"
        chips.append(f'<span class="chip {"ok" if ok else "no"}">{"✓" if ok else "✗"} {name}</span>')
    t_ok = any(v["mcnemar_one_sided_p"] < 0.05 for k, v in tr.items() if k.startswith("bitcut"))
    chips.append(f'<span class="chip {"ok" if t_ok else "no"}">{"✓" if t_ok else "✗"} Transfer test</span>')
    return dict(BASE8=f"{float(k8.group(1))*100:.1f}", OR8=f"{float(k8.group(2))*100:.1f}",
                T_BASE=f"{tr['base']['acc']*100:.1f}", T_BC=f"{tr['bitcut_a1']['acc']*100:.1f}", T_LO=f"{min(bc)*100:.1f}", T_HI=f"{max(bc)*100:.1f}", T_N=f"{tr['base']['n']:,}",
                LABELS=labels, P2CHIPS="".join(chips))


def phase4():
    txt = (ROOT / "results/report_4.txt").read_text()
    rows, ratios = [], []
    for K, bc, pa, r, v in re.findall(r"K=(\d+): BitCut \[[^\]]*\] median (\d+); passive \[[^\]]*\] median (\d+); ratio ([\d.]+)x (\w+)", txt):
        assert v == "PASS"
        ratios.append(float(r))
        rows.append(f'<tr class="rv"><td><span class="k">K = {K}</span></td><td><span class="n hot">{bc}</span></td>'
                    f'<td><span class="n dim">{pa}</span></td><td><span class="n">{r}×</span></td></tr>')
    assert len(rows) == 3 and "P2: PASS" in txt
    return dict(P4ROWS="".join(rows), P4LO=f"{min(ratios):.2f}", P4HI=f"{max(ratios):.2f}")


def phase3():
    txt = (ROOT / "results/phase3/report.txt").read_text()
    m = re.search(r"K=8:\s+base pick ([\d.]+), oracle ([\d.]+), change (-?[\d.]+) points, signal gate (\w+)", txt)
    assert m and m.group(4) == "FAIL"
    return dict(P3K8=f"{float(m.group(2))*100:.1f}", P3BASE=f"{float(m.group(1))*100:.1f}")


def links():
    vid = re.search(r"\((\d+:\d\d), 1080p\)", (ROOT / "video/README.md").read_text()).group(1)
    hf = re.search(r"([\d.]+) of 16 questions at ([\d.]+)%", (ROOT / "docs/index.html").read_text())
    return dict(VIDEO_LEN=vid, HF_Q=hf.group(1), HF_ACC=hf.group(2))


def bars(calls16):
    lo, hi = math.log2(16), math.log2(4096)
    w = lambda c: f"{(math.log2(c) - lo) / (hi - lo) * 100:.1f}%"
    rows = [("me", "BitCut", calls16["bitcut"]), ("pb", "Passive Bayes", calls16["passive"]),
            ("bl", "GRPO, tuned", calls16["grpo_sub"]), ("bl", "ES, tuned", calls16["es_sub"])]
    out = []
    for cls, name, c in rows:
        width, label = (w(c), f"{c:,}") if c else ("100%", "not reached in 4,096")
        out.append(f'<div class="bar {cls} rv"><span class="nm">{name}</span><span class="tr"><i style="--w:{width}">{label}</i></span></div>')
    return "".join(out)


def main():
    calls, ratios = report_1b()
    txt = (ROOT / "results/report_1b.txt").read_text()
    p2r = [float(x) for x in re.findall(r"vs passive ([\d.]+)x", txt)]
    amps = [a for v in json.loads(re.search(r"per seed: (\{.*\})", txt).group(1).replace("{8", '{"8"').replace(", 16", ', "16"').replace(", 32", ', "32"')).values() for a in v]
    run1 = medians(ROOT / "results/runs.csv", "compressible", 32, "bitcut")[-1][1]
    k16 = medians(ROOT / "results/runs_1b.csv", "compressible", 16, "bitcut")
    assert crossing(k16)[0] == calls[16]["bitcut"]
    v = dict(lastask())
    v.update(phase2())
    v.update(phase4())
    v.update(phase3())
    v.update(links())
    assert v['P3BASE'] == v['BASE8']
    v.update(BC16=f"{calls[16]['bitcut']}", RLO=f"{min(ratios.values()):.0f}", RHI=f"{max(ratios.values()):.0f}",
             P2LO=f"{min(p2r):.1f}", P2HI=f"{max(p2r):.1f}", AMP=f"{min(amps):.1f}–{max(amps):.1f}",
             RUN1=f"{run1:.1f}", BARS=bars(calls[16]))
    q = float(v["LA_Q"])
    v["BOXES"] = "".join('<span class="on"></span>' if i + 1 <= q else (f'<span class="on" style="background:linear-gradient(90deg,var(--hot) {(q-i)*100:.0f}%,transparent 0)"></span>' if i < q else "<span></span>") for i in range(16))
    html = (DECK / "template.html").read_text()
    for k, val in v.items():
        html = html.replace("{{" + k + "}}", val)
    left = re.findall(r"\{\{\w+\}\}", html)
    assert not left, left
    visible = re.sub(r"<[^>]+>", " ", html)
    html = html.replace("/*FONTS*/", font_css(visible))
    (DECK / "index.html").write_text(html)
    print("wrote", DECK / "index.html", f"{len(html)/1024:.0f} KB")
    print({k: val for k, val in v.items() if k not in ("BARS", "BOXES", "P2CHIPS", "P4ROWS")})


if __name__ == "__main__":
    main()
