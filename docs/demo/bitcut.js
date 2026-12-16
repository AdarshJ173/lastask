// BitCut toy world in the browser: a JavaScript re-implementation of
// bitcut/env.py (compressible world) and bitcut/core.py (particle posterior,
// exact Bayes per check, BALD choice, resample + Metropolis moves).
// Its random numbers differ from NumPy's, so runs here are new draws of the
// same experiment, not replays of the committed seeds.
export const A = 8, F = 128, DX = 32, LAMBDA = 0.35, MU = 1.0;

export function rng(seed) {
  let s = seed >>> 0;
  const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  let spare = null;
  const n = () => { if (spare !== null) { const v = spare; spare = null; return v; }
    let a, b, r; do { a = 2 * u() - 1; b = 2 * u() - 1; r = a * a + b * b; } while (r >= 1 || r === 0);
    const m = Math.sqrt(-2 * Math.log(r) / r); spare = b * m; return a * m; };
  return { u, n, int: k => Math.floor(u() * k) };
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const unit = v => { const n = Math.hypot(...v); return v.map(x => x / n); };

export function makeWorld(K, seed, nPool = 4096, nTest = 1000) {
  const r = rng(seed * 7919 + K);
  const W = Array.from({ length: A }, () => Array.from({ length: F }, () => Float64Array.from({ length: DX }, r.n)));
  // orthonormal basis P (F x K) by Gram-Schmidt, stored as K columns
  const P = [];
  while (P.length < K) {
    let v = Array.from({ length: F }, r.n);
    for (const p of P) { const c = dot(v, p); v = v.map((x, i) => x - c * p[i]); }
    P.push(unit(v));
  }
  const dir = unit(Array.from({ length: K }, r.n));
  const theta = Array.from({ length: F }, (_, i) => P.reduce((s, p, k) => s + p[i] * dir[k], 0));
  let noise = Array.from({ length: F }, r.n);
  for (const p of P) { const c = dot(noise, p); noise = noise.map((x, i) => x - c * p[i]); }
  noise = unit(noise);
  const feats = n => {
    const G = new Float64Array(n * A * K), B = new Float64Array(n * A), y = new Int32Array(n);
    const g = new Float64Array(F), x = Float64Array.from({ length: DX });
    for (let j = 0; j < n; j++) {
      for (let d = 0; d < DX; d++) x[d] = r.n();
      let best = -Infinity;
      for (let a = 0; a < A; a++) {
        for (let f = 0; f < F; f++) { let s = 0; const w = W[a][f]; for (let d = 0; d < DX; d++) s += w[d] * x[d]; g[f] = s / Math.sqrt(DX); }
        const t = dot(g, theta);
        B[j * A + a] = LAMBDA * t + MU * dot(g, noise);
        for (let k = 0; k < K; k++) G[(j * A + a) * K + k] = dot(g, P[k]);
        if (t > best) { best = t; y[j] = a; }
      }
    }
    return { G, B, y, n };
  };
  return { K, dir, pool: feats(nPool), test: feats(nTest) };
}

const EPS = 0.02;
const h2 = p => { p = Math.min(Math.max(p, 1e-12), 1 - 1e-12); return -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p)); };

// pass probability of every answer of prompt j under particle theta
function q(set, j, K, th, out) {
  let mx = -Infinity;
  for (let a = 0; a < A; a++) { let s = set.B[j * A + a]; const o = (j * A + a) * K; for (let k = 0; k < K; k++) s += set.G[o + k] * th[k]; out[a] = s; if (s > mx) mx = s; }
  let z = 0; for (let a = 0; a < A; a++) { out[a] = Math.exp(out[a] - mx); z += out[a]; }
  for (let a = 0; a < A; a++) out[a] = EPS + (1 - 2 * EPS) * out[a] / z;
  return out;
}

export class Learner {
  constructor(world, seed, active, { M = 1024, nCand = 128, mh = 10, priorSd = 3 } = {}) {
    Object.assign(this, { world, active, M, nCand, mh, priorSd, K: world.K });
    this.r = rng(seed * 31 + (active ? 1 : 2));
    this.theta = Array.from({ length: M }, () => Float64Array.from({ length: this.K }, () => this.r.n() * priorSd));
    this.logw = new Float64Array(M).fill(-Math.log(M));
    this.obs = []; this.calls = 0; this.buf = new Float64Array(A);
  }
  weights() { let mx = -Infinity; for (const l of this.logw) mx = Math.max(mx, l); const w = this.logw.map(l => Math.exp(l - mx)); const s = w.reduce((a, b) => a + b); return w.map(x => x / s); }
  mean() { const w = this.weights(), m = new Float64Array(this.K); this.theta.forEach((t, i) => { for (let k = 0; k < this.K; k++) m[k] += w[i] * t[k]; }); return m; }
  step() {
    const P = this.world.pool, w = this.weights(), K = this.K;
    let j, a, qa;
    if (this.active) {
      let best = -1;
      for (let c = 0; c < this.nCand; c++) {
        const jj = this.r.int(P.n), qbar = new Float64Array(A), hbar = new Float64Array(A);
        for (let m = 0; m < this.M; m++) { if (w[m] < 1e-12) continue; q(P, jj, K, this.theta[m], this.buf); for (let b = 0; b < A; b++) { qbar[b] += w[m] * this.buf[b]; hbar[b] += w[m] * h2(this.buf[b]); } }
        for (let b = 0; b < A; b++) { const info = h2(qbar[b]) - hbar[b]; if (info > best) { best = info; j = jj; a = b; } }
      }
    } else {
      // passive Bayes: one random prompt, an answer sampled from the posterior-mean policy
      j = this.r.int(P.n);
      const mth = this.mean(); let mx = -Infinity; const s = [];
      for (let b = 0; b < A; b++) { let v = P.B[j * A + b]; for (let k = 0; k < K; k++) v += P.G[(j * A + b) * K + k] * mth[k]; s.push(v); mx = Math.max(mx, v); }
      const p = s.map(v => Math.exp(v - mx)), z = p.reduce((x, y) => x + y); let u = this.r.u() * z; a = 0;
      while (a < A - 1 && (u -= p[a]) > 0) a++;
    }
    const y = a === P.y[j] ? 1 : 0;              // the verifier
    for (let m = 0; m < this.M; m++) { qa = q(P, j, K, this.theta[m], this.buf)[a]; this.logw[m] += y ? Math.log(qa) : Math.log1p(-qa); }
    this.obs.push([j, a, y]); this.calls++;
    const ww = this.weights(); if (1 / ww.reduce((s, x) => s + x * x, 0) < this.M / 2) this.resampleMove(ww);
  }
  loglik(th) {
    let s = -0.5 * dot(th, th) / this.priorSd ** 2;
    for (const [j, a, y] of this.obs) { const p = q(this.world.pool, j, this.K, th, this.buf)[a]; s += y ? Math.log(p) : Math.log1p(-p); }
    return s;
  }
  resampleMove(w) {
    const M = this.M, K = this.K, u0 = this.r.u(); let c = 0, i = 0; const nt = [];
    for (let m = 0; m < M; m++) { const u = (u0 + m) / M; while (i < M - 1 && c + w[i] < u) { c += w[i]; i++; } nt.push(Float64Array.from(this.theta[i])); }
    this.theta = nt; this.logw.fill(-Math.log(M));
    // proposal covariance (2.38^2 / K) * cov, via Cholesky
    const mu = new Float64Array(K); nt.forEach(t => t.forEach((v, k) => mu[k] += v / M));
    const C = Array.from({ length: K }, () => new Float64Array(K));
    for (const t of nt) for (let a = 0; a < K; a++) for (let b = 0; b <= a; b++) C[a][b] += (t[a] - mu[a]) * (t[b] - mu[b]) / (M - 1);
    const L = Array.from({ length: K }, () => new Float64Array(K)), sc = 2.38 ** 2 / K;
    for (let a = 0; a < K; a++) for (let b = 0; b <= a; b++) {
      let s = sc * C[a][b] + (a === b ? 1e-6 : 0); for (let k = 0; k < b; k++) s -= L[a][k] * L[b][k];
      L[a][b] = a === b ? Math.sqrt(Math.max(s, 1e-12)) : s / L[b][b];
    }
    const cur = nt.map(t => this.loglik(t));
    for (let s = 0; s < this.mh; s++) for (let m = 0; m < M; m++) {
      const z = Array.from({ length: K }, this.r.n), prop = Float64Array.from(nt[m]);
      for (let a = 0; a < K; a++) for (let b = 0; b <= a; b++) prop[a] += L[a][b] * z[b];
      const nl = this.loglik(prop);
      if (Math.log(this.r.u()) < nl - cur[m]) { nt[m] = prop; cur[m] = nl; }
    }
  }
  accuracy() {
    const T = this.world.test, m = this.mean(), K = this.K; let ok = 0;
    for (let j = 0; j < T.n; j++) { let best = -Infinity, arg = 0;
      for (let a = 0; a < A; a++) { let s = T.B[j * A + a]; for (let k = 0; k < K; k++) s += T.G[(j * A + a) * K + k] * m[k]; if (s > best) { best = s; arg = a; } }
      ok += arg === T.y[j]; }
    return ok / T.n;
  }
  baseAccuracy() { const T = this.world.test; let ok = 0; for (let j = 0; j < T.n; j++) { let best = -Infinity, arg = 0; for (let a = 0; a < A; a++) if (T.B[j * A + a] > best) { best = T.B[j * A + a]; arg = a; } ok += arg === T.y[j]; } return ok / T.n; }
  // particles projected on (true direction, a fixed direction orthogonal to it)
  project(e2) { return this.theta.map(t => [dot(t, this.world.dir), dot(t, e2)]); }
}
