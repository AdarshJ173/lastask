# LastAsk demo video

`LastAsk_demo.mp4` (1:51, 1080p) is a live screen recording of a real terminal and browser
running this repository, with a voice-over made locally by Kokoro (no API key) and burned-in captions.

| Scene | What runs |
|---|---|
| Project page | `docs/` served locally |
| Demo | `python demo.py`, answers typed live (illustrative weights) |
| Plug in + tests | `video/plug_in.py`, `python -m unittest -v test_lastask` (70,000 cases) |
| MovieLens 1M | `video/results_1m.py`, which averages the committed `summary-1m.csv` |
| Chart | Paper, Fig. 2 |
| Verification budget | `video/verify_budget.py` (made-up checks and weights, real `decide`) |
| Close | Scorecard and reproduce sections of the project page |

The MovieLens numbers come from the committed results file; the dataset was not re-downloaded for the recording.
`production/` holds the narration, recording driver (Xvfb, xterm, Falkon, ffmpeg x11grab) and edit scripts.
Run the scene scripts from the repository root with `PYTHONPATH=.`.
