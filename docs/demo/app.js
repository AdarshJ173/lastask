import { weights, receipt } from "./lastask.js";

const $ = id => document.getElementById(id);
const model = await (await fetch("model.json")).json();
const S = model.scale, F = i => model.films[i];
const fmt = x => (x >= 0 ? "+" : "−") + (Math.abs(x) / S).toFixed(3);
const pct = x => (100 * x).toFixed(1) + "%";
$("s-asks").textContent = model.scores.lastask.asks.toFixed(1);
$("s-acc").textContent = pct(model.scores.lastask.accuracy);
$("s-acc0").textContent = pct(model.scores.ordinary.accuracy);

// Step 1: choose 16 seen films from the pool
const picked = new Set();
const poolEl = $("pool");
for (const q of model.pool) {
  const f = F(model.pool[q]);
  const b = document.createElement("button");
  b.className = "tile"; b.setAttribute("aria-pressed", "false");
  b.innerHTML = `<b>${f.title}</b><span>${f.year} · ${f.genres.slice(0, 2).join(", ")}</span>`;
  b.onclick = () => {
    if (picked.has(q)) picked.delete(q); else if (picked.size < 16) picked.add(q);
    syncPool();
  };
  poolEl.append(b);
}
function syncPool() {
  [...poolEl.children].forEach((b, q) => b.setAttribute("aria-pressed", picked.has(q)));
  $("count").textContent = `${picked.size} / 16`;
  $("go").disabled = picked.size !== 16;
}
$("auto").onclick = () => {
  const rest = model.pool.filter(q => !picked.has(q)).sort(() => Math.random() - .5);
  while (picked.size < 16) picked.add(rest.pop());
  syncPool();
};

// Step 2: the game
const shortlists = { Popular: null, Action: "Action", Comedy: "Comedy", "Sci-Fi": "Sci-Fi", Adventure: "Adventure", Thriller: "Thriller", Romance: "Romance" };
let qs = [], answers = [], lastask = true, list = "Popular", targets = [], bw = new Map(), checking = false, onResult = null;

function shortlist(name) {
  const g = shortlists[name];
  return model.candidates.map((f, c) => c)
    .filter(c => !g || F(model.candidates[c]).genres.includes(g))
    .sort((a, b) => F(model.candidates[b]).raters - F(model.candidates[a]).raters).slice(0, 6);
}
const chips = $("genres");
for (const name of Object.keys(shortlists)) {
  const b = document.createElement("button");
  b.className = "chip"; b.textContent = name; b.setAttribute("aria-pressed", name === list);
  b.onclick = () => { list = name; [...chips.children].forEach(x => x.setAttribute("aria-pressed", x === b)); setTargets(); render(); };
  chips.append(b);
}
function setTargets() {
  targets = shortlist(list);
  for (const c of targets) if (!bw.has(c)) bw.set(c, weights(model, c, qs));
}
function start() {
  qs = [...picked].sort((a, b) => a - b);
  bw = new Map(); answers = []; checking = false; onResult = null;
  setTargets();
  $("pick").hidden = true; $("play").hidden = false; $("done").hidden = true;
  render();
  $("play").scrollIntoView({ behavior: "smooth", block: "start" });
}
$("go").onclick = start;
function setMode(on) {
  lastask = on; $("on").setAttribute("aria-pressed", on); $("off").setAttribute("aria-pressed", !on); render();
}
$("on").onclick = () => setMode(true);
$("off").onclick = () => setMode(false);
$("restart").onclick = () => { $("play").hidden = true; $("pick").hidden = false; picked.clear(); syncPool(); $("pick").scrollIntoView({ behavior: "smooth" }); };
$("redo").onclick = () => { answers = []; checking = false; onResult = null; $("done").hidden = true; setMode(!lastask); };

// What to ask next. LastAsk on: the first unsettled film, its largest |w|
// still unread (lastask.decide's order). Off (or checking): all 16 in turn.
function next() {
  const rs = targets.map(c => ({ c, ...receipt(bw.get(c), answers) }));
  if (!lastask || checking) {
    const i = qs.findIndex((_, i) => answers[i] === undefined);
    return { rs, ask: i >= 0 ? i : null, cur: null };
  }
  const open = rs.find(r => r.state === 0);
  return { rs, ask: open ? open.next : null, cur: open ? open.c : null };
}

function render() {
  const { rs, ask, cur } = next();
  const n = answers.filter(a => a).length;
  $("asked").textContent = n;
  $("saved").textContent = ask === null ? 16 - n : "–";
  const T = $("targets"); T.innerHTML = "";
  for (const r of rs) {
    const f = F(model.candidates[r.c]), w = bw.get(r.c);
    const S0 = Math.abs(w.b) + w.w.reduce((s, x) => s + Math.abs(x), 0);
    const lo = r.C - r.R, hi = r.C + r.R, x = v => 50 + 50 * Math.max(-1, Math.min(1, v / S0));
    const cls = r.state === 1 ? "y" : r.state === -1 ? "n" : "";
    const label = r.state === 1 ? "you'd like it" : r.state === -1 ? "probably not" : "open";
    const li = document.createElement("li");
    if (r.c === cur) li.className = "cur";
    li.innerHTML = `<div class="top"><span class="t">${f.title}<small>${f.year}</small></span><span class="st ${cls}">${label}</span></div>
      <div class="track" title="C − R to C + R; settled once the bar is entirely on one side of 0"><div class="span ${cls}" style="left:${x(lo)}%;width:${Math.max(1, x(hi) - x(lo))}%"></div></div>`;
    T.append(li);
  }
  const why = $("why");
  if (ask !== null) {
    $("done").hidden = true;
    const f = F(model.pool[qs[ask]]);
    $("qn").textContent = `QUESTION ${n + 1}` + (lastask && !checking ? "" : " OF 16");
    $("qt").textContent = `Did you like ${f.title}${f.title.endsWith("?") ? "" : "?"}`;
    $("ans").hidden = false;
    if (cur !== null) {
      const r = rs.find(r => r.c === cur), t = F(model.candidates[cur]);
      $("qm").textContent = `Asked because it carries the most weight left for ${t.title}.`;
      why.innerHTML = `Receipt for ${t.title}: C = ${fmt(r.C)}, R = ${(r.R / S).toFixed(3)}<br>Still open: an answer left could flip it while |C| &lt; R.`;
    } else {
      $("qm").textContent = checking ? "Checking: asking the rest anyway." : `${f.year} · ${f.genres.join(", ")}`;
      why.innerHTML = lastask && !checking ? "" : "LastAsk is off, so all 16 are asked before predicting.";
    }
  } else {
    $("qn").textContent = "DONE";
    $("qt").textContent = lastask && !checking ? `Settled after ${n} answer${n === 1 ? "" : "s"}.` : "All 16 answered.";
    $("qm").textContent = ""; $("ans").hidden = true;
    why.innerHTML = lastask && !checking ? "Every bar sits entirely on one side of 0: C − R ≥ 0 means yes, C + R &lt; 0 means no. No answer left can change any of the six." : "";
    finish(rs, n);
  }
}

function finish(rs, n) {
  const yes = rs.filter(r => r.state === 1).map(r => r.c);
  const names = cs => cs.map(c => F(model.candidates[c]).title);
  const top = yes.slice().sort((a, b) => F(model.candidates[b]).mean - F(model.candidates[a]).mean)[0];
  const d = $("done"); d.hidden = false;
  let html = top !== undefined
    ? `<h3>Watch next: ${F(model.candidates[top]).title}</h3><p>You'd probably like ${names(yes).join(", ")}.</p>`
    : `<h3>None of these six look like a yes for you.</h3><p>Try another list above; your answers carry over.</p>`;
  const no = rs.filter(r => r.state === -1).map(r => r.c);
  if (no.length) html += `<p>Probably not: ${names(no).join(", ")}.</p>`;
  if (lastask && !checking) {
    onResult = rs.map(r => r.state).join();
    html += `<p class="cmp">${n} questions asked · ${16 - n} not needed · without LastAsk: 16</p>`;
    if (n < 16) html += `<p><button class="btn" id="check">Answer the other ${16 - n} anyway to check</button></p>`;
  } else if (checking) {
    const same = rs.map(r => r.state).join() === onResult;
    html += `<p class="cmp">${same ? "✓ Same six predictions after all 16 answers." : "✗ The predictions changed. Please report this as a bug."}</p>`;
  } else {
    html += `<p class="cmp">16 questions asked. Switch LastAsk on and answer again to see how many it needs.</p>`;
  }
  d.innerHTML = html;
  const c = $("check");
  if (c) c.onclick = () => { checking = true; d.hidden = true; render(); };
}

function answer(y) {
  const { ask } = next();
  if (ask === null) return;
  answers[ask] = y; render();
}
$("yes").onclick = () => answer(1);
$("no").onclick = () => answer(-1);
document.addEventListener("keydown", e => {
  if ($("play").hidden || e.target.closest("input")) return;
  if (e.key === "y" || e.key === "ArrowLeft") answer(1);
  if (e.key === "n" || e.key === "ArrowRight") answer(-1);
});
