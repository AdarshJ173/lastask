// LastAsk in the browser. A line-by-line port of lastask.decide and of the
// weight generator in study.py (forward + rounding in study.evaluate).
// webdemo/check.mjs runs it against cases written by the Python code.

// numpy.rint: round half to even
export function rint(x) {
  const r = Math.round(x);
  return (Math.abs(x - Math.trunc(x)) === 0.5 && r % 2 !== 0) ? r - 1 : r;
}

// Integer bias and weights for candidate c (index into model.candidates)
// and question films qs (indices into model.pool), as study.evaluate builds them.
export function weights(model, c, qs) {
  const { A, v, b } = model.params, S = model.scale;
  const t = model.films[model.candidates[c]];
  const w = qs.map(q => {
    const p = model.films[model.pool[q]];
    const [aff, cnt] = model.pairs[c][q];
    const x = [p.mean, t.mean, aff, cnt, Math.abs(p.mean), 1];
    let out = 0;
    for (let j = 0; j < 12; j++) {
      let s = 0;
      for (let i = 0; i < 6; i++) s += x[i] * A[i][j];
      out += Math.tanh(s) * v[j];
    }
    return rint(out * S);
  });
  return { b: rint((b[0] * t.mean + b[1]) * S), w };
}

// lastask.decide: read largest |w| first, stop when C - R >= 0 or C + R < 0.
export function decide(bias, w, ask) {
  let center = bias, radius = w.reduce((s, x) => s + Math.abs(x), 0);
  const asked = [];
  const order = w.map((_, i) => i).sort((i, j) => Math.abs(w[j]) - Math.abs(w[i]));
  for (const i of order) {
    if (center >= radius || center < -radius) break;
    const y = ask(i);
    if (y !== 1 && y !== -1) throw new Error("expected a binary vote (-1 or +1)");
    asked.push(i);
    center += w[i] * y;
    radius -= Math.abs(w[i]);
  }
  return { decision: center >= radius ? 1 : -1, lower: center - radius, upper: center + radius, asked };
}

// The receipt for one candidate given the answers known so far
// (answers[i] in {1, -1, undefined} for question i of the 16).
export function receipt(bw, answers) {
  let C = bw.b, R = 0, next = -1, big = -1;
  bw.w.forEach((wi, i) => {
    const y = answers[i];
    if (y === 1 || y === -1) C += wi * y;
    else { R += Math.abs(wi); if (Math.abs(wi) > big) { big = Math.abs(wi); next = i; } }
  });
  const state = C - R >= 0 ? 1 : (C + R < 0 ? -1 : 0);
  return { C, R, state, next };
}

// The demo's recommender. Candidates are tried best-known first (highest
// average approval among the reference users); the first one whose decision
// is "yes" is the recommendation. With LastAsk on, a candidate's question
// order is its own largest |w| first (exactly lastask.decide's order), answers
// are shared across candidates, and nothing is asked once every receipt it
// needs is settled. With LastAsk off, all 16 are asked first.
export function order(model, genre) {
  return model.candidates
    .map((f, c) => ({ c, f: model.films[f] }))
    .filter(x => !genre || x.f.genres.includes(genre))
    .sort((a, b) => b.f.mean - a.f.mean || a.c - b.c)
    .map(x => x.c);
}

export function step(model, qs, answers, lastask, genre, cache = new Map()) {
  const bwOf = c => { if (!cache.has(c)) cache.set(c, weights(model, c, qs)); return cache.get(c); };
  if (!lastask) {
    const i = qs.findIndex((_, i) => answers[i] === undefined);
    if (i >= 0) return { ask: i };
  }
  const checked = [];
  for (const c of order(model, genre)) {
    const r = receipt(bwOf(c), answers);
    checked.push({ c, ...r });
    if (r.state === 1) return { pick: c, checked };
    if (r.state === 0) return { ask: r.next, cand: c, checked };
  }
  return { pick: null, checked };
}
