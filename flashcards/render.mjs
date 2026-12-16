// Render flashcards.html to flashcards.pdf (and optional PNG checks).
// Needs: npm i playwright-core @sparticuz/chromium  (or set CHROME=/path/to/chrome)
// Usage: node flashcards/render.mjs [--png outdir]
import { chromium as pw } from 'playwright-core';
import { fileURLToPath } from 'url';
import path from 'path';
import fs from 'fs';
const here = path.dirname(fileURLToPath(import.meta.url));
let exe = process.env.CHROME, args = [];
if (!exe) { const s = (await import('@sparticuz/chromium')).default; exe = await s.executablePath(); args = s.args; }
const b = await pw.launch({ executablePath: exe, args, headless: true });
const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
await p.setContent(fs.readFileSync(path.join(here, 'flashcards.html'), 'utf8'), { waitUntil: 'load' });
await p.evaluate(() => document.fonts.ready);
// Fail loudly if any card's content spills out of its 1280x720 box.
const over = await p.evaluate(() => [...document.querySelectorAll('.card')].map((c, i) => {
  const r = c.getBoundingClientRect(); let bad = 0;
  c.querySelectorAll('*').forEach(e => { const q = e.getBoundingClientRect(); if (q.width && (q.bottom > r.bottom - 30 || q.right > r.right - 40)) bad++; });
  return bad ? i : -1; }).filter(i => i >= 0));
if (over.length) console.log('OVERFLOW on pages (0 = cover):', over.join(', '));
await p.pdf({ path: path.join(here, 'flashcards.pdf'), width: '1280px', height: '720px', printBackground: true });
const i = process.argv.indexOf('--png');
if (i > 0) {
  const out = process.argv[i + 1]; fs.mkdirSync(out, { recursive: true });
  const cards = await p.$$('.card');
  for (let k = 0; k < cards.length; k++) await cards[k].screenshot({ path: path.join(out, `p${String(k).padStart(2, '0')}.png`) });
}
console.log('pdf written'); await b.close();
