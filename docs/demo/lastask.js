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
