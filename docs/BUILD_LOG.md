# Build log

This file records what was built in each phase, which files were touched, the test
results, every place where the build differs from `BUILD_SPEC.md` (and why), and which
parts were written by an AI tool. You can copy from the **AI tool usage** section into the
report.

> **Honesty note.** The spec asks for this log to be updated after every phase. During
> the build the notes were kept in the working session, and this file was written in one
> pass at the end (Phase 8). The content per phase is accurate, but the timing is not:
> it was not appended phase by phase.

Build date: 10 December 2026. Machine: Windows 11, Python 3.13.6 (see deviation D1).

---

## AI tool usage (summary for the report)

* **The whole codebase was generated with Claude Code** (Anthropic's coding agent),
  working from `BUILD_SPEC.md`. That covers every file in `src/`, `scripts/`, `tests/`
  and `config/`, plus this log and the README.
* **B6, "use AI to generate at least one component":** the alert rule engine
  `src/cloud/rules.py` was written by Claude Code from the rule table in the spec. Its
  module docstring says so.
* **AI at runtime** (inside the app, not during the build): Google Gemini, free tier, used
  only for (a) the Q&A agent, (b) the alert investigator and (c) the one-sentence summary.
  It is never called per frame or per row. Every AI feature has a deterministic offline
  fallback, which is what the shipped demo uses (see D8).
* Claude Code also looked up the current Gemini model ID in the official docs
  (ai.google.dev) before writing `config/settings.yaml` (see D3).

---

## Phase 1: skeleton, config, models, camera, georef, zones

**Built**
* Project layout from spec Section 5, `pytest.ini`, `.gitignore`,
  `.streamlit/secrets.toml.example`, `requirements.txt` and `requirements-video.txt`.
* `config/settings.yaml` holds every threshold (nothing is hard-coded in Python), and
  `config/property_map.json` holds the zone polygons, landmarks, GPS origin and dock.
* `src/config.py` loads settings (with overrides) and provides time helpers such as the
  night window and midnight-crossing times.
* `src/models.py` defines the pydantic models passed between modules: Detection,
  Telemetry, UploadRow, Batch, Sighting, Event, Alert, LogEntry and others.
* `src/sim/camera.py` is a pinhole camera model: ground↔pixel conversion and the
  camera's ground footprint, clipped at 150 m.
* `src/cloud/georef.py` converts between GPS and local metres. `src/cloud/zones.py`
  answers "which zone is this point in" using shapely.

**Tests:** `test_camera` (5), `test_georef` (3), `test_zones` (4). All pass.

## Phase 2: scenario generator and frame renderer

**Built**
* `src/sim/scenario.py` simulates the patrol: the drone hovers 60–120 s at each waypoint,
  goes back to the dock to recharge from 00:55, and takes off again at 01:45. It also
  simulates the actors A1–A8 (the blue truck coming in twice, the parked white car, a
  second white car, the person loitering at midnight, a person entering the restricted
  area over the back fence, the grey car entering while the drone is docked, a red car
  on the road, and others), and records ground truth.
* `src/sim/render.py` writes `frames.jsonl`: one simulated detector output plus telemetry
  per second, with heartbeats while docked. It also writes `ground_truth.json` and a
  preview image, `preview.png`. Fixed seed 42, so every run gives the same output.
* `scripts/generate_scenario.py` runs the generator from the command line.

**Result:** 26,152 frames covering 18:00 → 02:00, and `preview.png` was saved.

**Deviation D5** (actor timing) applies here.

## Phase 3: edge module

**Built** (`src/edge/`)
* `detector.py` passes the simulated detections through and has an optional, lazy YOLO
  hook (not used by default).
* `colour.py`: below 0.6 confidence the colour is reported as `unknown` rather than
  guessed. It also has an optional image colour classifier with white balance.
* `text_parser.py` reads the assignment's text format (`Time 00:01, location: gate`,
  `Frame 1: blue truck at gate`) and handles midnight rollover.
* `backup_rule.py` is the offline backup rule. Anything in the restricted area at night
  raises a local alarm straight away and writes it to a file, even when there is no
  internet.
* `uploader.py` is a first-in, first-out upload queue. During the 21:30–21:45 outage
  rows wait in the queue, then all arrive in time order.
* `edge_runner.py` ties these together.

**Tests:** `test_text_parser` (6), `test_colour` (4), `test_backup_rule` (2),
`test_uploader` (2). All pass. The uploader test confirms that a run with the outage
gives exactly the same sightings as a run without it.

## Phase 4: cloud module

**Built** (`src/cloud/`)
* `db.py` is the SQLite schema from the spec, plus a small `meta` table for run
  statistics.
* `grouping.py` turns detections into stable object IDs (`truck-blue-1`). It predicts
  speed, checks that a match is physically possible, fixes one-frame colour flips, drops
  one-frame noise, and gives a second object of the same type and colour its own ID
  (`car-white-2`).
* `coverage.py` records which zones the camera actually saw, and when.
* `events.py` derives IN, OUT, PARKED and LOITER events from each object's zone
  sequence. It uses hysteresis (no flicker at zone borders), and produces *inferred*
  events with a time window when the drone was not watching.
* `rules.py` is the deterministic alert rules (written by AI, see B6): NIGHT_ENTRY,
  PERSON_LOITER, VEHICLE_LOITER, RESTRICTED_NIGHT, REPEAT_ENTRY, DOUBLE_IN,
  GATE_UNWATCHED and EDGE_BACKUP, each with a cooldown.
* `frame_index.py` lets you query frames by time or by object ("show all truck events").
* `formatting.py` produces sentences in the brief's exact style ("Blue truck spotted at
  garage, 12:00.").
* `pipeline.py` and `scripts/run_pipeline.py` run everything end to end and print the
  acceptance checks.

**Tests:** `test_grouping` (5), `test_events` (7), `test_rules` (9), `test_frame_index`
(4), `test_formatting` (6), `test_end_to_end` (4). All pass. The full pipeline takes about
5–8 s, well under the 60 s target.

**Deviations D4, D6 and D7** apply here.

## Phase 5: AI agents

**Built** (`src/agent/`)
* `llm.py` wraps the Gemini API (`google-genai` SDK) with:
  * function calling
  * a response cache on disk (hash of model + prompt + tools)
  * a rate limiter (8 calls per minute)
  * retry with backoff when Google returns "too many requests" (HTTP 429)
  * fallback model IDs
  * a clean "unavailable" signal when there is no key
* `tools.py` holds the tools the agent can call: list objects, get events, count events,
  get alerts, get sightings, get coverage, frames, describe frame, zones and overview.
  Each returns JSON with `total_count`.
* `qa_agent.py` runs the Q&A loop (at most 6 tool calls). With no key, an offline router
  answers the six suggested questions and common variants using the same tools.
* `investigator.py` reviews high and critical alerts with the AI, or falls back to a
  deterministic assessment. Actions come from a fixed list.
* `summary.py` writes the one-sentence summary of the night, with a fallback.

**Tests:** `test_agent_fallback` (13) uses a fake LLM, with no real API calls, as the
spec requires. `test_agent_tools` (8). All pass.

**Real API run:** not done, because no Gemini API key was provided during the build.
The AI code path is tested only with a mock (see D8).

**Deviation D3** (model ID) applies here.

## Phase 6: dashboard, demo data, benchmark

**Built**
* `src/app/streamlit_app.py` has the 8 tabs:
  * Overview
  * Live map replay (with play, step and key moments)
  * Logs
  * Alerts (with investigator findings)
  * Frame index
  * Ask the agent
  * Try your own frames
  * Scale & design
* `data/demo/` is a prebuilt demo (database, drone track, edge alarms and benchmark),
  3.3 MB in total, under the 20 MB limit. The deployed app needs no generation step.
* `scripts/benchmark.py` covers edge and cloud throughput and RAM, plus real-deployment
  estimates. It also has a `--limit-memory` option that prints Docker instructions.

**Checked in a browser** (local run): all 8 tabs render with no server errors.
* Offline Q&A answered "How many times did the blue truck come in today?" with
  "2 times: 19:33, 22:07".
* "Try your own frames" produced "Person loitering at main gate, 00:01." from the brief's
  example.
* Fixed while testing:
  * KPI cards were unreadable in dark mode
  * the timeline axis stretched to a whole day
  * new chat messages appeared below the input box

**Benchmark** (`data/benchmark.json`, this laptop)

| | Result |
|---|---|
| Edge throughput | 10,231 frames/s, 4,270 detections/s |
| Edge loop peak RAM | 137 MB (85 MB above the Python baseline) |
| Cloud ingest | 5,077 rows/s |
| Cloud peak RAM | 161 MB |
| Time to derive all events | 0.15 s |
| Database size | 1.6 MB for one night |
| Dashboard process RAM | about 230 MB peak while clicking through all tabs |
| Estimated real deployment (5 fps, 24 h) | ≈180,000 sighting rows/day, ≈27 MB/day, ≈85 AI calls/day |

**Deviation D2** (Streamlit width parameter) applies here.

## Phase 7 (optional): YOLO on real video

**Not built.** The spec marks this phase as optional and says to build it only if the
user asks. The hooks for it are already in place (`detector.YoloDetector`,
`colour.classify_colour_from_image` and `requirements-video.txt`).

## Phase 8: README and final pass

**Built:** `README.md`, a plain-English, step-by-step guide covering install, generate,
run the pipeline, run the tests, run the dashboard, add the API key, benchmark, and
deploy (manual steps for you). This file was also written in this phase.

**Final test run:** `pytest`, **82 passed in 24 s**.

**Final pipeline run:** `python scripts/run_pipeline.py --scenario night_demo` finished in
about 8 s, and all six acceptance checks printed PASS.

---

## Deviations from the spec

| # | What the spec says | What was done | Why |
|---|---|---|---|
| D1 | Python 3.11 | Built and tested on **Python 3.13.6** | This is the only Python installed on the build machine. Every file was checked to parse with 3.11 grammar (no 3.12+ syntax), and `requirements.txt` uses version ranges that include 3.11-compatible releases. When deploying, pick Python 3.11 on Streamlit Cloud as the spec intends. *Not verified on a real 3.11 interpreter.* |
| D2 | (none; this is an API change) | The dashboard uses `width="stretch"` and `requirements.txt` asks for `streamlit>=1.50` | Streamlit 1.68 removed the old `use_container_width` argument. |
| D3 | "Check the current free-tier Flash model ID" | `model_id: gemini-3.8-flash`, with fallbacks `gemini-flash-latest` and `gemini-3.6-flash` | The docs checked on 2026-12-10 list `gemini-2.5-flash` as deprecated. The fallbacks protect against the ID changing again. The ID lives in `settings.yaml` as the spec requires. |
| D4 | Hysteresis: a new zone needs `zone_confirm_n` = 3 sightings; new tracks need several sightings | For **typed frames only** ("Try your own frames"), `zone_confirm_n` and `track_confirm_n` are 1 | A person types one line per object, so requiring 3 sightings would ignore every typed example. The camera pipeline still uses 3. Both values are in `settings.yaml` under `text_mode`. |
| D5 | Actor story times are approximate | Arrival times snap to the drone hover nearest the story time; the person at midnight arrives at 23:52 | It keeps the story ("person loitering around midnight") while making sure the drone actually watches the gate at that moment. |
| D6 | Events in a time window | `get_events` / `derive_events` also return PARKED and LOITER *stays* that overlap the window, not only ones that start inside it | Asking "what happened between 00:00 and 00:05?" should mention a person who has been loitering since 23:52. |
| D7 | (Windows detail) | If the database file is locked by another program, a "fresh" run empties the tables instead of deleting the file | Windows will not delete a file that is open elsewhere (for example in the dashboard). |
| D8 | "One real run with the API key if the user provides one" | No real Gemini call was made | No key was provided. The shipped demo was built with `--offline`, so its summary and investigator texts are the deterministic fallback versions. Adding a key and re-running `python scripts/run_pipeline.py --demo` replaces them with AI versions. |
| D9 | Update this log after every phase | Written once at the end | See the honesty note at the top. |

## Known limits (also in the README and on the Scale & design tab)

* **Video is simulated.** Detections come from a simulated detector, not real YOLO on
  real video, as the brief allows.
* **The second intruder's exit is missing.** The person who climbs the back fence into
  the restricted area (00:31) gets an IN event and two critical alerts, but no OUT
  event. They leave over the back fence while the camera is pointed elsewhere, and an
  exit is only logged when it is seen or can be inferred at the gate.
* **One night only.** "Today" for repeat entries means the patrol night, which starts at
  06:00.
* **AI texts in the demo are offline fallbacks** until a key is added (D8).

## Safety and housekeeping

* No git commands were run: no commits, no pushes, no remote and no GitHub repository.
  You do all of that yourself (see the README).
* No secrets are stored in any file. `.streamlit/secrets.toml.example` contains only a
  placeholder, and the real `secrets.toml` and `.env` are in `.gitignore`.
