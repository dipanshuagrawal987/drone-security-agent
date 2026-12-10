# Drone Security Analyst Agent

A prototype for the FlytBase assignment. A security drone docked at a property patrols all
night. A small **edge** program on the drone notices things (cars, trucks, people), and a
**cloud** program turns those sightings into logs, IN/OUT events and alerts using
plain, predictable rules. An **AI agent** (Google Gemini, free tier) answers your
questions about the night, reviews serious alerts and writes a one-sentence summary.

```
 Edge (on the drone, ~4 GB RAM)          Cloud (Streamlit app + SQLite)             AI (Gemini, optional)
 ─────────────────────────────          ───────────────────────────────            ─────────────────────
 detector output + telemetry   ──────▶  camera maths → object IDs → zones   ──▶    Q&A agent (tool calls)
 colour "unknown" if unsure    queue     IN / OUT / PARKED / LOITER events          alert investigator
 offline backup alarm          during    deterministic alert rules                  one-sentence summary
                               outages   frame index, dashboard                     (all have offline fallbacks)
```

The video is **simulated**: text descriptions plus simulated detector output, as the brief
allows. One full night (18:00 → 02:00) is generated from a fixed random seed, so every run
gives exactly the same result.

Contents:
1. [What you need](#1-what-you-need)
2. [Install (one time)](#2-install-one-time)
3. [Generate the simulated night](#3-generate-the-simulated-night)
4. [Run the pipeline](#4-run-the-pipeline)
5. [Run the tests](#5-run-the-tests)
6. [Open the dashboard](#6-open-the-dashboard)
7. [Add the Gemini API key (optional)](#7-add-the-gemini-api-key-optional)
8. [Rebuild the demo data the app ships with](#8-rebuild-the-demo-data-the-app-ships-with)
9. [Benchmark (speed and memory)](#9-benchmark-speed-and-memory)
10. [Put it on the internet (Streamlit Community Cloud)](#10-put-it-on-the-internet-streamlit-community-cloud)
11. [Where things are](#11-where-things-are)
12. [Known limits](#12-known-limits)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. What you need

* **Python 3.11 or newer.** Download it from <https://www.python.org/downloads/>.
  On Windows, tick **"Add python.exe to PATH"** in the first installer screen.
* About 500 MB of free disk space.
* No GPU, and no paid service. The Gemini key is optional and free.

All commands below are typed in a terminal:
* **Windows:** open the Start menu, type **PowerShell** and press Enter.
* **Mac:** open **Terminal**.

First move into the project folder. Replace the path with wherever the folder is on your
computer:

```powershell
cd "C:\Users\<you>\Desktop\Flytbase assignment"
```

## 2. Install (one time)

**Step 1: create a private Python environment** (a folder called `.venv` that keeps this
project's libraries separate from everything else):

```powershell
python -m venv .venv
```

**Step 2: switch it on.** You need to repeat this every time you open a new terminal.

Windows (PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```
Mac / Linux:
```bash
source .venv/bin/activate
```
Your prompt now starts with `(.venv)`.

> If Windows says *"running scripts is disabled on this system"*, run this once and then
> try again: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (answer **Y**).

**Step 3: install the libraries** (takes 1–3 minutes):

```powershell
pip install -r requirements.txt
```

`requirements-video.txt` (YOLO and OpenCV) is **not** needed. It is only for an optional
real-video experiment, and it is large.

## 3. Generate the simulated night

```powershell
python scripts/generate_scenario.py
```

This writes `data/scenarios/night_demo/`:
* `frames.jsonl`: 26,152 frames, one per second, each holding detections and drone
  telemetry
* `ground_truth.json`: what really happened, used by the tests
* `preview.png`: a quick picture of the property, the drone route and every actor's path

You can skip this step: the next step creates the scenario automatically if it is missing.
Add `--force` to regenerate it from scratch.

## 4. Run the pipeline

```powershell
python scripts/run_pipeline.py --scenario night_demo
```

This runs the edge, then the cloud, over the whole night. It takes about 5–10 seconds,
then prints the logs, IN/OUT events, all alerts and the acceptance checks. You should see:

```
Acceptance checks:
  [PASS] Blue truck: 2 entries, 2 exits, REPEAT_ENTRY alert
  [PASS] Person loitering at main gate around midnight: high alert
  [PASS] Second white car got its own ID (car-white-2) while the first was parked
  [PASS] Grey car: inferred IN with a time window inside the recharge absence
  [PASS] Restricted-area intrusion: critical alert from both the edge and the cloud
  [PASS] Red car on the road: no IN event
```

The results go into `data/cloud.db`, a SQLite database that the dashboard reads.
Add `--offline` to make sure no Gemini call is made even if a key is set.

## 5. Run the tests

```powershell
pytest
```

You should see `82 passed` in about 25 seconds. The tests never call the real Gemini
API; they use a fake one.

## 6. Open the dashboard

```powershell
streamlit run src/app/streamlit_app.py
```

Your browser opens at <http://localhost:8501>. If it doesn't, open that address yourself.
Stop the dashboard with **Ctrl + C** in the terminal.

The 8 tabs:

| Tab | What it shows |
|---|---|
| **Overview** | One-sentence summary, key numbers, a timeline of the night, latest alerts, and entries and exits |
| **Live map replay** | The property map with the drone, its camera view and every object. Use **Play**, **Step forward** or **Key moments** to jump to an event |
| **Logs** | Every log line ("Blue Ford F150 entered at main gate, 22:07."), with filters |
| **Alerts** | All alerts by severity, with the alert investigator's findings for high and critical ones |
| **Frame index** | Query any frame by time or by object; includes a **Show all truck events** button |
| **Ask the agent** | Chat about the night ("How many times did the blue truck come in today?"). Each answer shows the tools used |
| **Try your own frames** | Type frames in the assignment's format (`Time 00:01, location: gate` / `Frame 1: blue truck at gate`) and see the logs and alerts they produce |
| **Scale & design** | Benchmark numbers, real-deployment estimates, how it is built, and known limits |

Which data the dashboard uses:
* If `data/cloud.db` exists (you ran step 4), the dashboard uses it.
* Otherwise it uses the prebuilt copy in `data/demo/`.
* If neither exists, it runs the pipeline itself on first start (about 10 s).

## 7. Add the Gemini API key (optional)

Without a key everything still works. The chat uses a built-in offline router that
answers the common questions, and the summary and investigator use fixed rules. The
sidebar says **"Offline mode: no Gemini key"**.

To switch on the AI agent:

1. Go to <https://aistudio.google.com/apikey>, sign in with a Google account and click
   **Create API key**. It is free. Copy the key.
2. In the project folder, copy the example file `.streamlit/secrets.toml.example` to a new
   file named `.streamlit/secrets.toml`.
3. Open `.streamlit/secrets.toml` in a text editor, replace `paste-your-key-here` with your
   key and save. The line should look like `GEMINI_API_KEY = "AIza..."`.
4. Restart the dashboard. The sidebar now says **"AI agent: Gemini key found"**.

Alternatively, set an environment variable for the current terminal only:
```powershell
$env:GEMINI_API_KEY = "your-key-here"
```

**Never share or commit the key.** `.streamlit/secrets.toml` is listed in `.gitignore`,
so git will not pick it up.

Free-tier limits are handled automatically:
* calls are limited to 8 per minute
* answers are cached in `data/cache/`
* if Google says "too many requests", the app waits and retries, then falls back to
  offline mode

If Google renames the model, edit `gemini.model_id` in `config/settings.yaml`. The current
model names are listed at <https://ai.google.dev/gemini-api/docs/models>.

## 8. Rebuild the demo data the app ships with

`data/demo/` holds a ready-made copy of the night (about 3 MB). The online app uses it, so
it never has to generate anything. To rebuild it, for example after adding your key so that
the summary and investigator texts come from the AI:

```powershell
python scripts/run_pipeline.py --demo
```

## 9. Benchmark (speed and memory)

```powershell
python scripts/benchmark.py
```

This prints how fast the edge and cloud run and how much memory they use, and writes
`data/benchmark.json` (the Scale & design tab shows it). Results on the build laptop:

* **Edge:** about 10,000 frames/s, peak RAM about 137 MB
* **Cloud:** about 5,000 rows/s, peak RAM about 160 MB, database 1.6 MB per night
* **Dashboard:** about 230 MB

**Optional: prove the edge fits in 4 GB of RAM.** This needs Docker Desktop installed.
Run the following to print the exact Docker command:

```powershell
python scripts/benchmark.py --limit-memory
```

That command runs the edge benchmark inside a container capped at 4 GB.

## 10. Put it on the internet (Streamlit Community Cloud)

**You do these steps yourself.** Nothing was uploaded or published for you. Both services
are free.

**A. Put the code on GitHub**
1. Create a free account at <https://github.com> if you don't have one.
2. Click **+** (top right) → **New repository**. Give it a name, e.g.
   `drone-security-analyst`. Choose **Public** (the free Streamlit plan needs a public
   repo, or private with extra permissions). Don't add a README. Click
   **Create repository**.
3. Upload the project, either way:
   * **Easiest:** on the new repository's page click **uploading an existing file**,
     then drag in the project's files and folders. **Leave out** `.venv`, `data/cloud.db`,
     `data/scenarios`, `data/night_demo`, `data/tmp` and `.streamlit/secrets.toml`.
     **Do include** `data/demo/`.
   * **With git** (if installed), in the project folder:
     ```powershell
     git init
     git add .
     git commit -m "Drone Security Analyst Agent"
     git branch -M main
     git remote add origin https://github.com/<your-user>/<your-repo>.git
     git push -u origin main
     ```
     `.gitignore` already leaves out the virtual environment, working data and secrets.
4. **Before you publish, check** that `.streamlit/secrets.toml` (your key) is **not** in the
   repository.

**B. Connect Streamlit Community Cloud**
1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   * **Repository:** your repo
   * **Branch:** `main`
   * **Main file path:** `src/app/streamlit_app.py`
4. Open **Advanced settings**:
   * **Python version:** choose **3.11**.
   * **Secrets:** paste this line with your real key:
     `GEMINI_API_KEY = "your-key-here"`. You can skip it to run in offline mode.
5. Click **Deploy**. The first start takes a few minutes while the libraries install.
   You then get a public link you can put in the report.

To change the key later: open the app's **⋮** menu → **Settings** → **Secrets**.

## 11. Where things are

```
config/settings.yaml        every threshold and setting (night window, loiter times, model ID, ...)
config/property_map.json    zone shapes (main gate, driveway, parking, garage, back yard, restricted, road)
src/sim/                    the simulated night: camera model, drone patrol, actors, frame writer
src/edge/                   edge: detector, colour, text parser, backup alarm, upload queue
src/cloud/                  cloud: database, object IDs, coverage, events, alert rules, frame index
src/agent/                  Gemini wrapper, agent tools, Q&A agent, investigator, summary
src/app/streamlit_app.py    the dashboard
scripts/                    generate_scenario.py, run_pipeline.py, benchmark.py
tests/                      82 automatic tests
data/demo/                  prebuilt demo used by the online app
assets/                     put your architecture diagrams (PNG) here; the dashboard shows them
docs/BUILD_LOG.md           what was built in each phase, deviations from the spec, AI usage
```

Every source file starts with a short plain-English explanation of what it does and why.

## 12. Known limits

* **Simulated video.** Detections come from a simulated detector, not real YOLO on real
  video. Hooks for a real detector exist (`requirements-video.txt`), but that optional
  phase was not built.
* **Colour at night is unreliable.** When the detector is unsure it reports "unknown"
  rather than guessing, so you may see IDs like `van-unknown-1`.
* **Unwatched moments are inferred, not seen.** While the drone recharges (00:55–01:45)
  the gate is not watched. The grey car's entry is shown as "entered between 00:51 and
  01:45 (not observed directly)".
* **The back-fence intruder's exit is not logged.** The person who enters the restricted
  area at 00:31 raises two critical alerts, but they leave over the back fence while the
  camera is pointed elsewhere, so there is no OUT event.
* **One night, one property.** "Today" for repeat entries means the patrol night, which
  starts at 06:00.
* **The shipped demo AI texts are offline fallbacks.** No real Gemini call was made during
  the build, because no key was provided. Add a key and run
  `python scripts/run_pipeline.py --demo` to get AI-written ones.

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | Reinstall Python and tick "Add python.exe to PATH", or try `py` instead of `python`. |
| `No module named ...` | The environment isn't switched on. Run step 2's activate command again, then `pip install -r requirements.txt`. |
| Dashboard shows old results | Run `python scripts/run_pipeline.py` again, then press **R** in the browser (or use the ⋮ menu → **Rerun**). |
| "The process cannot access the file because it is being used" | Close the dashboard (Ctrl + C), then run the pipeline again. |
| Chat says "offline mode" although you added a key | Check the spelling `GEMINI_API_KEY` and the quotes in `secrets.toml`, then restart the dashboard. If Google rejected the model name, update `gemini.model_id` in `config/settings.yaml`. |
| Port 8501 already in use | Another dashboard is still running. Close it, or run `streamlit run src/app/streamlit_app.py --server.port 8502`. |
