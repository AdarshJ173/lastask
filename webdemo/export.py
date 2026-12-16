"""Export the LastAsk browser demo model: python webdemo/export.py ML1M_DIR OUT.json

ML1M_DIR holds ratings.dat and movies.dat from the official MovieLens 1M zip
(ratings.dat is checked against the same SHA-256 as study.py).

What it does, with nothing new learned:
1. Builds the 1M table and the seed-0 split exactly as study.py does.
2. Trains the seed-0 LastAsk lambda = 0.1 model (study.fit, strength 0.1) and
   the ordinary model (strength 0), and scores both on the seed-0 test
   episodes with study.evaluate, so the page can quote this exact model.
3. Writes the six-feature inputs the network needs for a fixed set of films:
   a pool of very widely rated films (the questions) and candidate films (the
   recommendations). Only per-film and per-pair aggregates over the reference
   users are written, never an individual rating.
4. Writes fixed test cases (integer weights and receipts from lastask.decide)
   so webdemo/check.mjs can prove the JavaScript matches the Python.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, json, re
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import study
from lastask import decide

N_POOL, N_CAND, SEED, SCALE = 40, 48, 0, 1000000


def titles(path):
    out = {}
    for line in Path(path).read_bytes().decode("latin-1").splitlines():
        mid, name, genres = line.split("::")
        m = re.match(r"^(.*) \((\d{4})\)$", name.strip())
        name, year = (m.group(1), int(m.group(2))) if m else (name, None)
        # "Matrix, The" -> "The Matrix"; also "Godfather: Part II, The"-style endings
        m2 = re.match(r"^(.*), (The|A|An|Les|La|Le|Il|Das|Die|El)( \(.*\))?$", name)
        if m2:
            name = f"{m2.group(2)} {m2.group(1)}{m2.group(3) or ''}"
        out[int(mid) - 1] = dict(title=name, year=year, genres=genres.split("|"))
    return out


def ref_stats(table, seed):
    """The reference-user statistics inside study.features, same RNG draw."""
    rng = np.random.default_rng(seed)
    ref = np.split(rng.permutation(len(table)), [len(table)//2, 3*len(table)//4])[0]
    a = table[ref]
    mask = abs(a)
    mean = (a.sum(0)+2)/(mask.sum(0)+10)
    residual = a-mask*mean
    count = mask.T @ mask
    affinity = (residual.T @ residual)/(count+10)
    return mean, affinity, count, mask.sum(0)


def weights(params, mean, affinity, count, t, p):
    """Integer weights and bias for target t and question films p, as study.evaluate."""
    p = np.asarray(p)
    x = np.stack([mean[p], mean[t]+np.zeros_like(mean[p]), affinity[t, p]*4,
                  np.log1p(count[t, p])/4, np.abs(mean[p]), np.ones_like(mean[p])], -1).astype(float)
    _, w, b = study.forward(params, x[None], np.array([float(mean[t])]))
    return int(np.rint(b[0]*SCALE)), np.rint(w[0]*SCALE).astype(int).tolist()


def main(src, out):
    src = Path(src)
    table = study.data("1m", src / "ratings.dat")
    info = titles(src / "movies.dat")
    train, test = study.features(table, SEED)
    model = study.fit(train, SEED, 0.1)
    dense = study.fit(train, SEED, 0.0)
    scores = {}
    for name, params, mode in [("lastask", model, "robust10"), ("ordinary", dense, "dense")]:
        rows = np.array([r[3:] for r in study.evaluate(test, params, mode, SEED)], float)
        scores[name] = dict(accuracy=float(rows[:, 0].mean()), asks=float(rows[:, 1].mean()))
    mean, affinity, count, n = ref_stats(table, SEED)

    known = [i for i in np.argsort(-n) if i in info]
    pool = known[:N_POOL]
    # Candidates: widely rated films outside the pool whose zero-question
    # decision is open for most 16-film question sets (otherwise the answers
    # would not matter and the demo would only show the population favourite).
    rng = np.random.default_rng(123)
    subsets = [rng.choice(pool, 16, replace=False) for _ in range(64)]
    cands = []
    for t in known[N_POOL:400]:
        opn = 0
        for s in subsets:
            b, w = weights(model, mean, affinity, count, t, s)
            r = sum(map(abs, w))
            opn += not (b >= r or b < -r)
        if opn / len(subsets) >= 0.9:
            cands.append(t)
        if len(cands) == N_CAND:
            break

    films = pool + cands
    def f32(v):
        return float(np.float32(v))
    data = dict(
        source="MovieLens 1M (GroupLens), seed-0 split of study.py; aggregates over reference users only",
        scale=SCALE,
        params=dict(A=model[0].tolist(), v=model[1].tolist(), b=model[2].tolist()),
        scores=scores,
        films=[dict(id=int(i), **info[i], mean=float(mean[i]), raters=int(n[i])) for i in films],
        pool=list(range(N_POOL)),
        candidates=list(range(N_POOL, len(films))),
        # per candidate, per pool film: [float32(affinity*4), float32(log1p(count)/4)]
        pairs=[[[float((affinity[t, p]*4)), float(np.log1p(count[t, p])/4)] for p in pool] for t in cands],
    )
    # Fixed cases for the JS check
    cases = []
    rng = np.random.default_rng(7)
    for k in range(400):
        ci = int(rng.integers(len(cands)))
        qs = sorted(rng.choice(N_POOL, 16, replace=False).tolist())
        votes = rng.choice([-1, 1], 16).tolist()
        b, w = weights(model, mean, affinity, count, cands[ci], [pool[q] for q in qs])
        proof = decide(b, w, lambda j: votes[j])
        cases.append(dict(cand=ci, qs=qs, votes=votes, b=b, w=w, decision=proof["decision"],
                          asked=[i for i, _ in proof["asked"]], lower=proof["lower"], upper=proof["upper"]))
    data["cases"] = cases
    Path(out).write_text(json.dumps(data, separators=(",", ":")))
    print(json.dumps(scores), len(cands), "candidates")


if __name__ == "__main__":
    main(*sys.argv[1:3])
