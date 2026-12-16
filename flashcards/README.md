# LastAsk and BitCut flashcards

`flashcards.pdf` is a 53-card deck that explains this repository in plain words: what LastAsk and BitCut are, why they matter, what worked, what did not, and how it was built. One question per card, one short answer, numbers taken from `RESULTS.md`, `results/` and the LastAsk summaries.

Rebuild it:

```
python3 flashcards/build.py            # writes flashcards/flashcards.html (fonts inlined)
node flashcards/render.mjs             # writes flashcards/flashcards.pdf
```

`render.mjs` needs `playwright-core` and a Chromium (`@sparticuz/chromium`, or set `CHROME` to a Chromium path). `build.py` reads `RESULTS.md` each time, so the Phase 3 card shows the result once that section has a verdict.
