# Drone Security Analyst Agent

A prototype for the FlytBase assignment, built on **real drone footage**.

**Live dashboard: <https://drone-security-agent-auair.streamlit.app>** (Streamlit Community Cloud). To try it with your own input, see the [Demo](#demo-frames--telemetry-in-analysis-out). The alert recommendations and flight summaries were written by Gemini; the chatbot uses Gemini when the app has a key and daily quota left, and offline mode otherwise.

- An **edge** program on the drone only *senses*: what objects are in each frame (type,
  colour, box), plus the drone's GPS, height and heading.
- A **cloud** program does the *reasoning*: it turns those facts into object IDs, ground
  positions, movement events ("white car coming towards the start point, 28 km/h") and
  alerts, using plain, predictable rules.
- **AI agents** (Google Gemini, free tier, optional) answer questions about the flight in a
  chatbot and review the serious alerts. Without an AI key everything still works, in an
  "offline mode" that uses fixed answer templates.
- A **dashboard** with two pages, *Data log* and *Chatbot*, shows the results.

Everything was run twice: once with the dataset's hand-labelled boxes standing in for a
perfect detector (**Stage A**), and once with a real detector, **YOLO26 nano**, finding
objects on its own (**Stage B**). The two are then compared.

> **Real drone footage of public roads (AU-AIR). No property layout is assumed; movement is
> described relative to the flight start point.** There are no zones, gates or fences: the
> "flight start point" (where the drone took off) stands in for the drone's dock.

---

## Contents

1. [Demo: frames + telemetry in, analysis out](#demo-frames--telemetry-in-analysis-out)
2. [How it works](#how-it-works)
3. [The data](#the-data)
4. [What the results show](#what-the-results-show)
5. [Alerts and their rules](#alerts-and-their-rules)
6. [Set up your laptop (once)](#set-up-your-laptop-once)
7. [Redo everything, step by step](#redo-everything-step-by-step)
8. [Use the AI (optional)](#use-the-ai-optional)
9. [Put the dashboard online (once)](#put-the-dashboard-online-once)
10. [How updates reach the live app](#how-updates-reach-the-live-app)
11. [Known limits](#known-limits)
12. [Where things are](#where-things-are)
13. [Build history and version control](#build-history-and-version-control)

---

## Demo: frames + telemetry in, analysis out

This shows the whole journey with **your own input**: a folder of frames plus a telemetry
file goes into the laptop (the "edge"). The laptop runs YOLO and Gemini on it and pushes
only the raw facts to GitHub. The hosted dashboard (the "cloud") then works out the object
IDs, movement, events and alerts itself, and shows them.

```
LAPTOP (edge)                                GITHUB          STREAMLIT CLOUD (cloud)
frames/ + telemetry.csv
  -> YOLO (GPU) + colour -> raw facts
  -> Gemini: one line per detection
  -> automatic push of this run only  ------> repository --> the app picks the run up
                                                              -> reasons on it (IDs, movement,
                                                                 events, alerts)
                                                              -> Data log + Chatbot show it
```

**It is a batch journey, not live streaming:** the run appears on the hosted dashboard
**2–4 minutes after** the laptop pushes it, which is the time Streamlit Cloud takes to
redeploy.

First do the one-time [laptop setup](#set-up-your-laptop-once), including the dataset and the
Gemini key. Then open the project folder in VS Code, choose **Terminal → New Terminal**, and
switch on the environment:

```powershell
.venv\Scripts\Activate.ps1
```

**1. Make a test input from AU-AIR** (60 seconds of real flight; about 10 seconds to run):

```powershell
python scripts/export_test_input.py --session 20190829091111 --start 1900 --seconds 60 --out test_inputs/gate_demo
```

You should see `Done: 176 frames (60.0 s, 09:20:05 to 09:21:05), 12.7 MB`. The folder
`test_inputs/gate_demo/` now has `frames/` (the images) and `telemetry.csv` (time, GPS,
height, heading). There are **no boxes or labels** in it, so everything found later comes
from YOLO. `--list` shows other good windows. For a busier scene, try the roundabout:
`--session 20190905142119 --start 1700 --seconds 60 --out test_inputs/roundabout_demo`.

**2. Run the edge on it and push the result** (about 1 minute):

```powershell
python scripts/run_folder.py --frames test_inputs/gate_demo/frames --telemetry test_inputs/gate_demo/telemetry.csv --name my_demo
```

Give each run a new `--name`; a name that is already used is refused. You will see five
numbered steps, each ending in a ✔ line:
1. **Input check:** frames, duration, altitude and heading, and the longest gap in the footage.
2. **Edge sensing:** a progress bar while YOLO runs on the GPU (about 30 frames/s), then the count of detections by type.
3. **Gemini:** up to 8 keyframes, then a line such as `13 described with 8 Gemini call(s)` and one example description.
4. **Run package:** `data/uploads/my_demo/` and its size (under 1 MB).
5. **Push:** `pushed as <commit>`.

A **Result** box ends the run, with the dashboard link.

**3. See it on the hosted dashboard:** wait 2–4 minutes, then open
<https://drone-security-agent-auair.streamlit.app>.
1. In the sidebar choose **Runs → Uploaded runs**, then pick `my_demo`. If it is not listed yet, wait a minute and press **Check for new runs**.
2. The **Data log** says "Reasoned by this dashboard (the cloud side) in 0.1 s from N edge rows". **Run details** shows your input files, the frame count, the GPU and Gemini's calls. The event log and **Object descriptions (Gemini)** show Gemini's lines next to the objects.
3. On the **Chatbot** page, ask "What did Gemini say about the objects?" or "Any alerts? Why?".

**If something goes wrong**
- **Input error:** the first step stops with a plain-English reason (e.g. "altitude_m … looks like millimetres") before anything runs. Fix the file and run again.
- **Gemini quota:** the free tier is about 20 calls a day per model. If it runs out, the run is still pushed with "pending" descriptions. Retry Gemini later, which also pushes again:
  ```powershell
  python scripts/run_folder.py --describe-only my_demo
  ```
- **Push problem:** for example no internet, or another change waiting in git. The run stays on disk and the message says what to do. When fixed:
  ```powershell
  python scripts/run_folder.py --push-only my_demo
  ```
- **No push at all:** add `--no-push` to keep a run on the laptop only, or `--no-describe` to skip Gemini.

**What YOLO finds:** YOLO is pre-trained on street-level photos. Looking straight down it
finds mostly cars and few people. On the first demo input it found 42 detections (41 cars,
1 person). That "person" was really a white car cut off at the edge, and Gemini, shown the
box, described it as a white car.

---

## How it works

```mermaid
flowchart LR
    subgraph EDGE["Edge (on the drone): senses only"]
        F["AU-AIR frame<br/>+ GPS, height, heading"] --> D["Detector<br/>Stage A: labelled boxes<br/>Stage B: YOLO26 nano"]
        D --> C["Colour of each box<br/>(white-balanced, or 'unknown')"]
        C --> R["Upload row:<br/>type, colour, box,<br/>drone position"]
        R --> B["Backup rule (works offline):<br/>person within 15 m of the<br/>start point -> local alarm"]
        R --> Q["Upload queue<br/>(holds rows during an outage)"]
    end
    subgraph CLOUD["Cloud: all the reasoning, plain rules"]
        Q --> G["Ground position<br/>(camera maths, calibrated pitch)"]
        G --> I["Object IDs<br/>type + colour + plausible distance"]
        I --> M["Movement: speed, direction,<br/>distance to the start point"]
        M --> E["Events: APPEARED, LEFT_VIEW,<br/>APPROACHING, MOVING_AWAY,<br/>STOPPED, LOITER"]
        E --> A["Alert rules<br/>(with cooldown)"]
        I --> DB[("Run database:<br/>sightings, coverage, alerts")]
        A --> DB
    end
    subgraph AI["AI agents (optional, Gemini)"]
        DB --> T["Read-only tools"]
        T --> QA["Chatbot"]
        T --> INV["Alert investigator<br/>(high/critical only)"]
    end
    DB --> UI["Dashboard:<br/>Data log + Chatbot"]
    QA --> UI
```

**Key ideas**

- **The edge never reasons.** It sends what it saw; object IDs, events and alerts are all
  worked out in the cloud. The one exception is a tiny backup rule that must work without
  internet: a person close to the start point raises a local alarm at once.
- **AI does judgement, code does rules.** Every event and alert comes from deterministic
  Python that is tested. The AI only answers questions and writes recommendations, and it
  only sees data through read-only tools. Each chatbot answer shows which tools it used.
- **Only three things are stored:** sightings (object ID, time, position), camera coverage
  and alerts. Events and frame descriptions are recalculated from them, so there is one
  source of truth.
- **The camera's tilt is not recorded in AU-AIR,** so it was measured from parked cars: a
  parked car must stay in one place on the ground as the drone moves. The main flight's
  camera looks almost straight down (80°), the second flight's is slanted (25°).

The original design diagrams from the first, simulated version (with zones and a gate) are
kept in `assets/` for reference; the diagram above is the current design.

---

## The data

**AU-AIR** is one of the very few public drone datasets with per-frame telemetry (GPS,
height, heading) and labelled vehicles and people. Two flights are used:

| Flight (session) | Time (real recording time) | View | What is in it |
|---|---|---|---|
| `20190829091111` (main) | 29 Aug 2019, 09:11–09:23 | camera almost straight down, 13–29 m up | a car park by a building, people, a road |
| `20190905142119` (second) | 5 Sep 2019, 14:22–14:33 | slanted camera, 10–31 m up | a roundabout with steady traffic |

The dataset (about 2.3 GB) stays on your own computer in `data/auair/`. It is never
uploaded to GitHub, because of its size and its licence.

**Credit:** Bozcan & Kayacan, "AU-AIR: A Multi-modal Unmanned Aerial Vehicle Dataset for Low
Altitude Traffic Surveillance", ICRA 2020 (<https://arxiv.org/abs/2001.11737>). Licence:
Creative Commons Attribution-NonCommercial-ShareAlike. The 2 MB test sample in
`tests/fixtures/auair_mini/` is shared under the same licence.

---

## What the results show

The full results are saved in `data/runs/` and shown in the dashboard. The comparisons
are written up in plain English in `data/runs/<flight>/comparison.md`.

| | Main flight, A (labels) | Main flight, B (YOLO) | Second flight, A (labels) | Second flight, B (YOLO) |
|---|---|---|---|---|
| Frames processed | 2,592 | 2,592 | 2,962 | 2,962 |
| Objects (IDs) | 19 | 7 | 79 | 45 |
| Movement events | 209 | 56 | 1,400 | 850 |
| Alerts | 51 | 19 | 68 | 34 |

- **YOLO looking straight down (main flight) is nearly blind.** It finds 7% of the labelled
  objects, because a model trained on street-level photos has rarely seen cars or people
  from above. When it does report something, it is right 84% of the time.
- **In the slanted view (second flight) it finds about 4 in 10 objects** and is right 58%
  of the time. People are hardest, and vans are never found as vans, because YOLO has no
  "van" category.
- **Everything gets worse above 20 m,** where objects look smaller.
- **The dataset's own boxes are loose** (often about twice the object's size). The spec's
  match rule (boxes overlapping by at least half) therefore undercounts YOLO. A fairer
  rule, "YOLO's box centre is inside the label", is reported next to it.
- **Speed:** on the laptop's RTX 3050, the whole edge step (reading the image, YOLO,
  colour) runs at 55–60 frames per second, more than 10 times faster than the footage's 5.

---

## Alerts and their rules

All numbers are in `config/settings.yaml`. The same rule cannot fire again for the same
object within 10 minutes, so one parked car cannot flood the list.

| Alert | Fires when | Severity |
|---|---|---|
| `CLOSE_APPROACH` | an object comes within 15 m of the flight start point | high for a person, medium for a vehicle |
| `PERSON_LOITER` | a person stays still for 60 s or more | high inside the demo after-hours window, otherwise medium |
| `VEHICLE_STOPPED_LONG` | a vehicle stays still for 2 minutes or more | medium |
| `REPEAT_APPEARANCE` | the same object ID appears again after 60 s or more out of view | low |
| `AFTER_HOURS_ACTIVITY` | anything appears inside the demo after-hours window | medium |
| `UNWATCHED_GAP` | no camera frames for 20 s or more | info |
| `EDGE_BACKUP` | the drone's own offline rule saw a person within 15 m of the start point | critical |

**The after-hours window is a demo setting: 09:15–09:20.** The real flights are in
daytime, so a realistic night window would never fire. This window covers part of the
main flight and is labelled "demo after-hours window" everywhere. Change it under
`after_hours:` in `config/settings.yaml`.

---

## Set up your laptop (once)

You need Windows with PowerShell, about 5 GB of free disk space, and for Stage B
preferably an NVIDIA graphics card. Every command below is typed in PowerShell **inside
the project folder**.

1. **Python 3.13.** If `python --version` does not say 3.13, install it from
   <https://www.python.org/downloads/> (tick "Add python.exe to PATH").
2. **Create the project's own Python environment** and switch it on:

   ```powershell
   python -m venv .venv
   ```
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   Do the second command again each time you open a new PowerShell window. The prompt
   then starts with `(.venv)`. If PowerShell says "running scripts is disabled", run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again. Or skip this
   step and type `.venv\Scripts\python.exe` instead of `python` in the commands below
   (and `.venv\Scripts\python.exe -m pytest` / `.venv\Scripts\python.exe -m streamlit run ...`
   for `pytest` and `streamlit`).
3. **Install PyTorch for NVIDIA graphics cards** (about 2 GB). This must come first,
   because the normal package index only has the version without GPU support. Skip it
   if you have no NVIDIA card: YOLO then runs on the processor, more slowly.

   ```powershell
   pip install torch==2.14.1+cu130 torchvision --index-url https://download.pytorch.org/whl/cu130
   ```
4. **Install everything else:**

   ```powershell
   pip install -r requirements-local.txt
   ```

   `requirements-local.txt` is for your laptop: it adds OpenCV (reads the images),
   PyTorch and Ultralytics (YOLO) and matplotlib (plots). The online dashboard only needs
   the lighter `requirements.txt`.
5. **Get the dataset.** You need two files:
   - `auair2019data.zip` (the images, about 2.2 GB)
   - `auair2019annotations.zip` (about 4 MB)

   The dataset's original web page is offline (checked December 2026). The authors
   published both files on Google Drive:
   - [images](https://drive.google.com/open?id=1pJ3xfKtHiTdysX5G3dxqKTdGESOBYCxJ)
   - [annotations](https://drive.google.com/open?id=1boGF0L6olGe_Nu7rd1R8N7YmQErCb0xA)

   These links come from the authors' own instructions and could not be re-checked
   automatically. Put both files, **still zipped**, into `data/auair/`. The programs read
   them straight from the zips; never unzip them.

---

## Redo everything, step by step

The finished results are already in the repository, so **you only need this to
reproduce them** or to try other settings. With the environment switched on
(`(.venv)` in the prompt):

**1. Check that everything works** (229 automatic tests, about a minute). They use the
2 MB sample in `tests/fixtures/auair_mini/`, never the full dataset (a test fails if it
tries to open it), no GPU and no AI.

```powershell
pytest
```

**2. (Optional) Measure the camera angle again** from parked cars, about 30 seconds. This
rewrites `config/auair_sessions.yaml` and the evidence plots
`data/runs/<flight>/calibration.png`. Skip it to keep the committed values.

```powershell
python scripts/calibrate_pitch.py
```

**3. Stage A: run both flights with the dataset's labels** (about 1.5 minutes):

```powershell
python scripts/run_auair.py --stage A
```

For each flight it writes `data/runs/<flight>/A_annotated/`:
- the database `cloud.db`
- the drone's path
- a run report
- the edge's own alarms
- 250–800 small thumbnails with boxes and object IDs drawn

It prints frames, detections, objects, events by type, alerts by rule and speed. Add
`--log 40` to also print the first 40 event-log lines and all alerts, or
`--session 20190829091111` for one flight only.

**4. Stage B: run both flights with YOLO** (about 2 minutes on an NVIDIA card).
YOLO never looks at the labels. The first run downloads the official model file
`models/yolo26n.pt` (5 MB), which is never uploaded to GitHub.

```powershell
python scripts/run_auair.py --stage B
```

**5. Compare the two stages** (seconds; no dataset or GPU needed). This writes
`data/runs/<flight>/comparison.md` (readable) and `comparison.json` (for the chatbot).

```powershell
python scripts/run_auair.py --compare
```

**6. (Optional) Plot every object's path** relative to the start point, about 2 minutes.
This writes `data/runs/<flight>/tracks.png`.

```powershell
python scripts/plot_tracks.py
```

**7. Open the dashboard.** It opens in your browser at <http://localhost:8501>. Stop it
with Ctrl+C in PowerShell.

```powershell
streamlit run src/app/streamlit_app.py
```

In the left sidebar, choose the page, the flight and the stage
(**A: annotated boxes** or **B: YOLO detections**).

- **Data log** has these parts:
  - a one-sentence summary
  - filters (time, type, colour, event, moving or stopped)
  - the event log, newest first
  - the alerts, with the investigator's recommendation for high and critical ones
  - the raw sightings table, with calculated columns shaded
  - a frame lookup with thumbnails and one-click "show all truck / person / car events"
  - CSV downloads
- **Chatbot:** type a question or click a suggestion, for example "Which person stood
  still the longest?". Under each answer, "How the agent got this" lists the data
  look-ups it made.

---

## Use the AI (optional)

Without a Gemini key, the chatbot, the alert recommendations and the one-line summaries
use fixed templates and are marked **offline mode**. To use Google Gemini instead:

1. Get a free API key at <https://aistudio.google.com/apikey>.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key
   between the quotes. This file is never uploaded to GitHub.
3. Redo the precomputed recommendations and summaries with the AI:

   ```powershell
   python scripts/run_auair.py --stage A --refresh-ai
   ```
   ```powershell
   python scripts/run_auair.py --stage B --refresh-ai
   ```

The chatbot then shows the badge **AI agent (Gemini)**. Gemini's answers are saved in
`data/ai_cache/` and reused, so a repeated question costs nothing. A built-in rate limit
keeps within the free tier. If Gemini is unavailable, answers fall back to offline mode
and say so.

---

## Put the dashboard online (once)

The repository is public, so Streamlit Community Cloud (free) can host the dashboard. It
uses only the saved results; it never needs the dataset, a GPU or YOLO.

**Done on 10 December 2026:** the app is live at
<https://drone-security-agent-auair.streamlit.app> (repository `main`,
`src/app/streamlit_app.py`, Python 3.13, no secrets yet). The shorter names
`drone-security-agent` and `drone-security-analyst` were already taken. The steps below are
for redoing it, for example under another account. The Gemini key was added on 10 December 2026. To change it, open
<https://share.streamlit.io>, choose the app's **⋮ → Settings → Secrets**, edit the line
`GEMINI_API_KEY = "<your key>"` and save. Then choose **⋮ → Reboot**, because the running
app only reads its secrets when it starts.

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app**, pick the repository `dipanshuagrawal987/drone-security-agent`,
   branch `main`, main file `src/app/streamlit_app.py`. Under **Advanced settings**,
   choose Python **3.13**, the version everything was tested with.
3. (Optional, for the AI) in **Advanced settings → Secrets**, paste
   `GEMINI_API_KEY = "<your key>"`. If you add it later, reboot the app afterwards
   (**⋮ → Reboot**).
4. Click **Deploy**. After a few minutes you get a link to share.

## How updates reach the live app

1. A run on the laptop (for example `python scripts/run_auair.py --stage A`) updates the
   results in `data/runs/`.
2. Claude Code checks them, commits them and pushes them to GitHub. Before each commit it
   makes sure there are no secrets, no dataset files and no model weights.
3. Streamlit Community Cloud notices the push and redeploys the app on its own, in about
   1–2 minutes.

---

## Known limits

These are honest limits of the data and the method. Each is explained with numbers in
`docs/BUILD_LOG.md`.

- **"Seen again" on busy roads.** An object's ID is type + colour + a number (for example
  `car-grey-2`). On a busy road a different grey car can later get the same ID, so a
  `REPEAT_APPEARANCE` alert there often means "a similar vehicle", not the same one. The
  rule is kept as it is by the owner's decision, and the dashboard says so.
- **Colour is often unknown.** About half the colour readings are "unknown" (small or dark
  boxes). When a colour is read, it is consistent (93–98% agreement).
- **Far positions are less precise.** With the slanted camera, objects 80–150 m away jitter
  by several metres, and boxes over 150 m away are not placed at all (32% of the second
  flight's labels). Some far vehicles get a false "approaching / moving away" pair.
- **The dataset's boxes are loose,** so Stage A positions sit slightly closer to the drone
  than Stage B's (by 0.1 m in the main flight, 1.1 m in the second). Some labels are
  missing (a parked car and a person without a box were seen).
- **The camera angle was measured, not recorded.** The main flight's angle rests on only 4
  parked cars, because the drone mostly hovers. The second flight's camera may tilt a
  little during the flight; one angle is used for the whole flight.
- **YOLO is the general pre-trained model, not fine-tuned** for drone views (the spec
  says not to fine-tune unless asked). It has no "van" class and sometimes reports
  billboards as trucks.
- **Uploaded runs are batch, not live.** A run pushed from the laptop appears on the hosted
  dashboard 2–4 minutes later, after Streamlit Cloud redeploys. Gemini describes only what YOLO
  found, on at most 8 keyframes per run, to stay inside the free quota.
- **Replay, not live.** The recorded flight is processed as a whole. Movement uses a
  2-second smoothing window, so on a live drone each event would be known about 1 second
  after its timestamp.
- **The free Gemini tier is small: 20 requests per day per model.** One chatbot question
  can take several requests (one per data look-up), so a busy day uses it up. The app then
  tries the next model (3.8, 3.7, 3.6, 3.5 Flash, then 3.5 Flash-Lite) and, when all are
  used up, answers in offline mode and says so. Quotas reset daily. Paid billing on the
  Google account removes this limit.

---

## Where things are

```
config/settings.yaml         thresholds and settings (rules, movement, after-hours window, YOLO)
config/auair_sessions.yaml   per flight: flight start point and measured camera angle
src/edge/                    edge: frame reader, detectors (labels / YOLO), colour, upload queue,
                             backup alarm
src/cloud/                   cloud: camera maths and calibration, GPS conversion, object IDs,
                             movement and events (motion.py), alert rules (rules.py), coverage,
                             storage (db.py), run pipeline, frame lookup, A vs B comparison
src/agent/                   Gemini wrapper, chatbot agent and its tools, alert investigator,
                             one-line summary, descriptions of detections (describe.py)
src/tools/                   console output for the demo, the safe automatic git push
src/app/streamlit_app.py     the dashboard (Data log + Chatbot)
scripts/export_test_input.py makes a demo input (frames + telemetry.csv) from AU-AIR
scripts/run_folder.py        the edge on a folder: YOLO + Gemini, then pushes the run (Demo section)
scripts/run_auair.py         runs Stage A / Stage B / the comparison / --refresh-ai
scripts/calibrate_pitch.py   measures the camera angle from parked cars
scripts/plot_tracks.py       object-path plots
data/runs/<flight>/          results (committed): calibration and track plots, comparison.md/.json,
                             and A_annotated/ and B_yolo/ with each run's database and thumbnails
data/uploads/<run>/          uploaded runs (raw edge facts, thumbnails, Gemini descriptions; committed)
data/ai_cache/               saved Gemini answers (committed, so the online app reuses them)
test_inputs/                 demo inputs made by export_test_input.py (your computer only)
data/auair/                  the dataset zips (your computer only, never uploaded)
models/                      the downloaded YOLO model (your computer only, never uploaded)
tests/                       229 automatic tests, and the 2 MB AU-AIR sample in tests/fixtures/
assets/                      the original (v1, simulated) design diagrams, for reference
docs/BUILD_LOG.md            what was built in each phase, every deviation, AI usage
BUILD_SPEC_V2.md             the build specification
```

---

## Build history and version control

The project was built in phases (BUILD_SPEC_V2), each tested, committed and pushed to
<https://github.com/dipanshuagrawal987/drone-security-agent> (`main`):

| Phase | What | Commit |
|---|---|---|
| 0 | Git/GitHub setup, snapshot, remove the simulation | `5a49d73` |
| 1 | Read AU-AIR frames and telemetry; labelled-box "detector"; colour | `41712ef` |
| 2 | Camera-angle calibration; movement relative to the start point; events and alerts | `91da0b3` |
| 3 | Stage A runs on both flights | `39fbe09` |
| 4 | Stage B: YOLO26 nano on the GPU | `dcbe6bd` |
| 5 | Stage B vs Stage A comparison | `c75c023` |
| 6 | Tests checked against the spec | `d625a5a` |
| 7 | Dashboard (two pages) and agents | `a224b33` |
| 8 | This README and the final build log | `7b85515` |
| V3 1–6 | Frames + telemetry in, analysis out: telemetry check, folder source, `run_folder.py`, Gemini descriptions, automatic push, the dashboard reasoning on uploaded runs | `9756f4c` … see BUILD_LOG |

The earlier version, which ran on a *simulated* night at a property, is preserved in git
history at commit `bcc1cd3` ("chore: snapshot before switching to AU-AIR real data").
`docs/BUILD_LOG.md` records every phase, every deviation from the spec and why, and which
parts were written by AI. All code, tests and documents in this version were written by
Claude Code, working from the spec and checking results against the real footage.
