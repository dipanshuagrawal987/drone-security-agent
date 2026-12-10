# Drone Security Analyst Agent

A prototype for the FlytBase assignment. An **edge** program on the drone only *senses*
(what objects are in each frame, plus the drone's GPS, height and heading). A **cloud**
program does the *reasoning*: it turns those facts into object IDs, movement events and
alerts using plain, predictable rules. An **AI agent** (Google Gemini, free tier) answers
questions about the flight and reviews serious alerts.

> **Status: rebuilt on real drone data (BUILD_SPEC_V2), Phases 0–7 done.**
> The pipeline, the comparison, the agents and the two-page dashboard all work. The final
> step-by-step guide (including putting the dashboard online) comes in Phase 8. The earlier
> version, which ran on a *simulated* night at a property, is preserved in git history at
> commit `bcc1cd3` ("chore: snapshot before switching to AU-AIR real data").

## The data: real drone footage of public roads (AU-AIR)

Real drone footage of public roads (AU-AIR). It was chosen because it is one of the very
few public drone datasets with per-frame telemetry and labelled vehicles and people. No
property layout is assumed; movement is described relative to the flight start point.

The dataset (about 2.3 GB) lives in `data/auair/` on your own computer only. It is never
uploaded to GitHub (`.gitignore` blocks it), because of its size and licence.

**Credit:** Bozcan & Kayacan, "AU-AIR: A Multi-modal UAV Dataset for Low Altitude Traffic
Surveillance", ICRA 2020. Licence: Creative Commons Attribution-NonCommercial-ShareAlike.

## Plan (BUILD_SPEC_V2)

| Phase | What | State |
|---|---|---|
| 0 | Git/GitHub setup, snapshot, remove the simulation | done |
| 1 | Read AU-AIR frames and telemetry; ground-truth "detector"; colour | done |
| 2 | Camera-pitch calibration; movement relative to the flight start point; new events and alerts | done |
| 3 | Stage A: full run using the dataset's labelled boxes | done |
| 4 | Stage B: the same pipeline with YOLO-nano on the raw frames (on the laptop GPU) | done |
| 5 | Compare Stage B with Stage A | done |
| 6 | Tests rewritten against small AU-AIR samples | done |
| 7 | Dashboard (Data log + Chatbot) and agents | done |
| 8 | Full README and build log | next |

## What you can run right now

One-time setup, in PowerShell inside the project folder:

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install torch==2.14.1+cu130 torchvision --index-url https://download.pytorch.org/whl/cu130
```
```powershell
pip install -r requirements-local.txt
```

The first command installs PyTorch built for NVIDIA graphics cards (about 2 GB). It must
come first, because the normal package index only has the version without GPU support.
Without an NVIDIA card, skip it: YOLO then runs on the processor, more slowly.

(`requirements-local.txt` is for your laptop: it adds OpenCV to read the AU-AIR
images, and PyTorch + Ultralytics to run YOLO. The online dashboard only needs the
lighter `requirements.txt`.)

Run all the automatic tests (184, under a minute). They use a 2 MB sample of 100 real frames in
`tests/fixtures/auair_mini/` and hand-built inputs, never the 2.3 GB dataset (a test fails
if it tries to open it), no GPU and no AI calls:

```powershell
pytest
```

With the AU-AIR zips in `data/auair/`, you can also redo the two Phase 2 steps:

```powershell
python scripts/calibrate_pitch.py
```

finds each session's camera angle from parked cars and its flight start point, and writes
`config/auair_sessions.yaml` plus the evidence plot `data/runs/<session>/calibration.png`
(about 30 seconds).

```powershell
python scripts/plot_tracks.py
```

runs the edge and cloud on both sessions with the dataset's labelled boxes and saves
`data/runs/<session>/tracks.png`: every object's path relative to the flight start point,
and its distance over time with its events (about 2 minutes).

```powershell
python scripts/run_auair.py --stage A
```

is the full Stage A run on both sessions (about 1.5 minutes). For each session it writes
`data/runs/<session>/A_annotated/`: the database (`cloud.db`: sightings, camera coverage,
alerts), the drone's path (`track.json`), the run report (`report.json`), the edge's own
alarms and about 250–800 small thumbnails with boxes and object IDs drawn. It prints
frames, detections, objects, events by type, alerts by rule and speed. Add `--log 40` to
also print the first 40 event-log lines and all alerts, or `--session 20190829091111` for
one session only.

```powershell
python scripts/run_auair.py --stage B
```

is the same run with **YOLO26 nano** finding the objects in the raw frames instead of
using the dataset's labels (it never looks at the labels). It runs on your NVIDIA GPU
(about 3 minutes for both sessions) and writes `data/runs/<session>/B_yolo/`. The first
run downloads the official model file `models/yolo26n.pt` (5 MB), which is never uploaded
to GitHub.

```powershell
python scripts/run_auair.py --compare
```

compares the two stages and writes `data/runs/<session>/comparison.md` (readable) and
`comparison.json` (for the chatbot). It needs only the two runs, not the dataset or a GPU.
Each of its four parts starts with one plain sentence:
1. how many of the labelled objects YOLO found, and how often it was right (overall, by type and by drone height)
2. whether the same objects, events and alerts came out
3. how consistent each object's colour reading is
4. how precise the ground positions are

The headline finding: YOLO, trained on street-level photos, finds about 40% of objects
in the slanted second flight but under 10% looking straight down in the main flight.

### Open the dashboard

```powershell
streamlit run src/app/streamlit_app.py
```

It opens in your browser and has two pages (pick them in the left sidebar, together with
the flight and the stage, **A: annotated boxes** or **B: YOLO detections**):

- **Data log:** a one-sentence summary, then filters (time, type, colour, event, moving or
  stopped), the event log, the alerts (high and critical ones with the investigator's
  recommendation), the raw sightings table (calculated columns are shaded), a frame lookup
  with thumbnails, and CSV downloads.
- **Chatbot:** ask about the flight, or click a suggested question. Under each answer,
  "How the agent got this" lists the data look-ups it made.

It only reads the saved results in `data/runs/`; it never needs the dataset or a GPU.

**AI (optional).** Without a Gemini key, the chatbot, the alert recommendations and the
summary use fixed templates and say "offline mode". To use Google Gemini (free tier),
copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key
there (never commit it). Then refresh the precomputed recommendations and summaries:

```powershell
python scripts/run_auair.py --stage A --refresh-ai
```
```powershell
python scripts/run_auair.py --stage B --refresh-ai
```

Gemini's answers are saved in `data/ai_cache/` and reused, so a repeated question costs
nothing.

**Known limit: "seen again".** An object's ID is its type + colour + a number (for example
`car-grey-2`). On a busy road, a different grey car can later get the same ID, so a
"seen again" alert there often means "a similar vehicle", not the same one. The rule is
kept as it is (your decision after the Phase 3 review) and the dashboard says so.

## Where things are

```
config/settings.yaml   thresholds and settings
config/auair_sessions.yaml  per session: flight start point and calibrated camera angle
src/edge/              edge: frame source, detectors (labels / YOLO), colour, upload queue, backup alarm
src/cloud/             cloud: camera maths and calibration, GPS conversion, object IDs, movement
                       events (motion.py), alert rules (rules.py), coverage, storage (db.py),
                       run pipeline, frame lookup, Stage A vs B comparison (compare.py)
src/agent/             Gemini wrapper, chatbot agent and its tools, alert investigator, summary
src/app/               dashboard: two pages, Data log and Chatbot
scripts/               run_auair.py, calibrate_pitch.py, plot_tracks.py, make_auair_fixture.py
data/runs/<session>/   calibration and track plots, comparison.md/.json, and one folder per
                       stage (A_annotated, B_yolo) with the run's database and thumbnails (committed)
data/ai_cache/         saved Gemini answers (committed, so the online dashboard reuses them)
tests/                 automatic tests
assets/                architecture diagrams
docs/BUILD_LOG.md      what was built in each phase, deviations, AI usage
BUILD_SPEC_V2.md       the current build specification
```

## Version control

From BUILD_SPEC_V2 on, Claude Code commits and pushes each finished phase to
<https://github.com/dipanshuagrawal987/drone-security-agent> (`main` branch) after its
tests pass and after checking that no secrets, dataset files or model weights are included.
