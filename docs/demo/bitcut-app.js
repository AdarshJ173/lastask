import { makeWorld, Learner } from "./bitcut.js";
const $ = id => document.getElementById(id);
const MAX = 200;
let seed = 1, world, L, hist, hit, running = false, token = 0;

// fixed direction orthogonal to the true rule, for the second plot axis
function ortho(dir) {
  let v = dir.map((_, i) => (i % 2 ? 1 : -1) * (i + 1));
  const c = v.reduce((s, x, i) => s + x * dir[i], 0); v = v.map((x, i) => x - c * dir[i]);
  const n = Math.hypot(...v); return v.map(x => x / n);
}
let e2;
function reset() {
  token++; running = false; $("run").textContent = "Run";
  S = 10; world = makeWorld(8, seed); e2 = ortho(world.dir);
  L = [new Learner(world, seed, true), new Learner(world, seed, false)];
  const base = L[0].baseAccuracy();
  hist = [[[0, base]], [[0, base]]]; hit = [null, null];
  $("seedlbl").textContent = `world ${seed}`;
  draw();
}
let S = 10;
function scatter(i, P) {
  const c = $("c" + i), g = c.getContext("2d"), W = c.width;
  g.clearRect(0, 0, W, W);
  const X = v => W / 2 + v / S * W / 2, Y = v => W / 2 - v / S * W / 2;
  g.strokeStyle = "#E4DFD7"; g.lineWidth = 2;
  g.beginPath(); g.moveTo(0, W / 2); g.lineTo(W, W / 2); g.moveTo(W / 2, 0); g.lineTo(W / 2, W); g.stroke();
  const w = L[i].weights();
  g.fillStyle = i ? "rgba(74,71,67,.35)" : "rgba(232,71,27,.35)";
  P[i].forEach(([a, b], m) => { const r = 2 + 6 * Math.sqrt(w[m] * L[i].M) / 4; g.beginPath(); g.arc(X(a), Y(b), Math.min(r, 6), 0, 7); g.fill(); });
  g.fillStyle = "#6F6A64"; g.font = "22px Inter, sans-serif"; g.fillText("along the true rule →", W - 230, W - 16);
}
function curve() {
  const s = $("curve"), x = c => 70 + 910 * c / MAX, y = a => 240 - 220 * a;
  const path = h => h.map(([c, a], k) => `${k ? "L" : "M"}${x(c).toFixed(1)},${y(a).toFixed(1)}`).join("");
  s.innerHTML = `<line x1="70" x2="980" y1="${y(.9)}" y2="${y(.9)}" stroke="#E4DFD7" stroke-width="2" stroke-dasharray="6 6"/>
  <text x="62" y="${y(.9) + 5}" font-size="14" text-anchor="end" fill="#6F6A64">90%</text>
  <text x="62" y="${y(0) + 5}" font-size="14" text-anchor="end" fill="#6F6A64">0%</text>
  <text x="62" y="${y(1) + 5}" font-size="14" text-anchor="end" fill="#6F6A64">100%</text>
  <text x="980" y="256" font-size="14" text-anchor="end" fill="#6F6A64">${MAX} checks</text>
  <path d="${path(hist[1])}" fill="none" stroke="#6F6A64" stroke-width="3" vector-effect="non-scaling-stroke"/>
  <path d="${path(hist[0])}" fill="none" stroke="#E8471B" stroke-width="3" vector-effect="non-scaling-stroke"/>`;
}
function draw() {
  const P = L.map(l => l.project(e2));
  const top = Math.max(10, ...P.flat(2).map(Math.abs)) * 1.08;
  S = Math.max(top, S * 0.97);
  for (const i of [0, 1]) {
    scatter(i, P);
    const h = hist[i][hist[i].length - 1];
    $("n" + i).textContent = L[i].calls;
    $("a" + i).textContent = Math.round(100 * h[1]) + "%";
    $("h" + i).textContent = hit[i] ?? "–";
  }
  curve();
}
async function run() {
  if (running) { running = false; $("run").textContent = "Run"; return; }
  if (hit[0] && hit[1] || L[0].calls >= MAX) reset();
  running = true; $("run").textContent = "Pause"; const my = token;
  while (running && my === token && L[0].calls < MAX && !(hit[0] && hit[1] && L[0].calls >= hit[1] + 10)) {
    for (const i of [0, 1]) {
      L[i].step();
      const a = L[i].accuracy(); hist[i].push([L[i].calls, a]);
      if (hit[i] === null && a >= 0.9) hit[i] = L[i].calls;
    }
    draw();
    await new Promise(r => setTimeout(r, 16));
  }
  if (my === token) { running = false; $("run").textContent = "Run again"; }
}
$("run").onclick = run;
$("new").onclick = () => { seed++; reset(); };
reset();
