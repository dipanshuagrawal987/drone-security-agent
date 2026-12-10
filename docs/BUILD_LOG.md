# Build log

> **How to read this log (December 2026).** The project was built twice.
> - **The current version** runs on real drone footage (AU-AIR) and follows `BUILD_SPEC_V2.md`. It is described in the sections **"V2 Phase 0" to "V2 Phase 8"** further down, which were written at the end of each phase. The final summary and the acceptance checklist are in **V2 Phase 8**, at the end.
> - **The first sections**, "AI tool usage" to "Safety and housekeeping", describe the earlier simulated version (zones, a gate, a night scenario). That version was removed in V2 Phase 0 and is kept in git history at commit `bcc1cd3`. Those sections are history and no longer describe the code.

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
  *(Superseded by BUILD_SPEC_V2 §12, which hands git and GitHub to Claude Code. See V2
  Phase 0 below.)*
* No secrets are stored in any file. `.streamlit/secrets.toml.example` contains only a
  placeholder, and the real `secrets.toml` and `.env` are in `.gitignore`.

---

# BUILD_SPEC_V2: real data only (AU-AIR)

Everything above this line describes the first, simulated build. From here on the
project follows `BUILD_SPEC_V2.md`: real AU-AIR drone footage of public roads, no zones,
movement relative to the flight start point, and a two-page dashboard.

## V2 Phase 0: git/GitHub setup and clean-up (10 December 2026)

### Git and GitHub (V2 §12.1)

* **Tools:** git 2.49.0 was already installed. The GitHub CLI was not, so the phase
  stopped until the user installed it (2.106.1) and signed in with `gh auth login`
  themself, via browser sign-in. The sign-in inside the app's terminal panel stalled at
  "Press Enter…"; it worked from a normal PowerShell window.
* **Identity:** `user.name` and `user.email` were already set in the user's global git
  config, so nothing was changed.
* **Repository:** `git init -b main`. The user confirmed name and visibility, and the
  repository was created as **public**: <https://github.com/dipanshuagrawal987/drone-security-agent>.
* **`.gitignore`** gained `data/auair/`, `data/runs/**/frames/`, `*.pt` and `*.onnx`.
  `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `.streamlit/secrets.toml`, `.claude/`,
  `Thumbs.db` and `.DS_Store` were already there.
* **Safety check before the first commit** passed:
  * 70 files, 4.4 MB in total, none larger than 50 MB
  * nothing from `data/auair/` or `.venv/`, and no model weights
  * the secret scan found only placeholders (`paste-your-key-here`, `<your key>`) and the
    words "token bucket"
* **Snapshot commit `bcc1cd3`**, "chore: snapshot before switching to AU-AIR real data",
  was pushed to `origin/main`. The complete simulated build can be recovered from this
  commit.

### Deleted (exact list, 27 paths, 24.2 MB)

| Path | Size |
|---|---|
| `data/scenarios/` | 9,923.2 KB |
| `data/night_demo/` | 1,655.3 KB |
| `data/demo/` | 3,260.5 KB |
| `data/tmp/` | 6,591.5 KB |
| `data/cache/` | 0.0 KB (empty) |
| `data/cloud.db` | 3,208.0 KB |
| `data/benchmark.json` | 2.0 KB |
| `data/edge_alarms.jsonl` | 0.4 KB |
| `src/sim/scenario.py` | 15.5 KB |
| `src/sim/render.py` | 8.2 KB |
| `src/edge/text_parser.py` | 7.0 KB |
| `tests/test_text_parser.py` | 1.7 KB |
| `scripts/generate_scenario.py` | 1.1 KB |
| `scripts/benchmark.py` | 7.5 KB |
| `tests/test_events.py` | 3.1 KB |
| `tests/test_rules.py` | 4.5 KB |
| `tests/test_grouping.py` | 2.8 KB |
| `tests/test_end_to_end.py` | 1.4 KB |
| `tests/test_uploader.py` | 2.0 KB |
| `tests/test_backup_rule.py` | 1.8 KB |
| `tests/test_frame_index.py` | 1.4 KB |
| `tests/test_agent_fallback.py` | 5.8 KB |
| `tests/test_agent_tools.py` | 2.5 KB |
| `BUILD_SPEC_ADDENDUM.md` | 20.9 KB |
| `src/cloud/zones.py` | 1.9 KB |
| `tests/test_zones.py` | 0.9 KB |
| `config/property_map.json` | 2.5 KB |

Also removed: the `__pycache__/` folders under `src/`, `tests/` and `scripts/` (stale
compiled copies of the deleted files), and the now-empty `src/sim/` package
(`src/sim/__init__.py`). The AU-AIR zips in `data/auair/` were not touched.

### Moved and adapted

* `src/sim/camera.py` → **`src/cloud/camera.py`** (moved with `git mv`, so its history is
  kept). Imports were updated in `src/cloud/coverage.py`, `src/cloud/georef.py`,
  `src/app/streamlit_app.py`, `tests/test_camera.py` and `tests/test_georef.py`. The
  docstring no longer mentions the simulator or the property map.
* **`src/cloud/georef.py`:** the GPS origin used to come from the deleted property map. It
  is now an explicit `origin` argument (`{"lat", "lon"}`, the flight start point from V2
  §4.4) on `gps_to_local`, `local_to_gps`, `drone_state_from` and `row_to_ground`. A
  missing origin raises a clear error instead of silently using a default.
* **`tests/test_georef.py`:** fixtures pass a fixed reference point instead of reading the
  property map, and one test was added: the reference point is required.
* **`tests/conftest.py`:** removed the fixtures that generated the simulated night and ran
  the old pipeline. Only the shared `settings` fixture remains.
* **`README.md`** was replaced with a short interim version: project status, the
  public-roads note and AU-AIR credit, the phase plan, and what can run right now. The
  old instructions referred to scripts and demo data that no longer exist. The full
  README is Phase 8.

### Tests

* **Pass (13):** `test_camera` (5), `test_georef` (4), `test_colour` (4).
* **Listed for rewrite:** `test_formatting`. It is on V2's keep list, but
  `src/cloud/formatting.py` imports the deleted zones, so it cannot run until the
  formatter is rewritten for the new movement events (Phase 2). V2 forbids tests that
  silently skip, so it was not marked as skipped.
* The 9 deleted scenario tests (and `test_zones` / `test_text_parser`) are rewritten
  against AU-AIR fixtures in Phase 6, per V2 §8.

### Known broken until later phases (kept on purpose: not on V2's deletion list)

These modules no longer import because they use the deleted zones, text parser or
simulation. V2 keeps and adapts them in Phases 1–7:
* **Edge:** `src/edge/detector.py`, `edge_runner.py` and `backup_rule.py`.
* **Cloud:** `src/cloud/coverage.py`, `events.py`, `rules.py`, `formatting.py`,
  `frame_index.py` and `pipeline.py`.
* **Agents:** `src/agent/tools.py`, `qa_agent.py`, `investigator.py` and `summary.py`.
* **Dashboard and scripts:** `src/app/streamlit_app.py` and `scripts/run_pipeline.py`
  (to be replaced by `scripts/run_auair.py`).

`src/config.py` still has `get_property_map()`, which nothing working calls any more. It
goes when its last callers are rewritten.

### Deviations

| # | V2 says | Done | Why |
|---|---|---|---|
| V0-1 | §12.1: create the repo, then commit | Committed locally first, then `gh repo create … --source . --push` | `gh repo create --push` needs at least one commit. The order on GitHub is the same: the snapshot is the repository's first commit. |
| V0-2 | §2: add `data/runs/*/frames/` to `.gitignore` "if large" | Added unconditionally | §12.1 step 6 lists it as required, and the frames would be large. |
| V0-3 | §2 keep list: "update fixtures" of `test_georef` | Also changed `georef.py`'s API (explicit `origin`) | Its only origin came from the deleted property map. An explicit flight-start-point argument is what V2 §4.4 needs anyway. |
| V0-4 | §2: keep `test_formatting` | Kept, but it cannot run yet | See Tests above. |

### AI usage

All Phase 0 changes were made by Claude Code: the git setup, the safety checks, the
deletions, the move and its import updates, the `georef.py` / `test_georef.py` /
`conftest.py` edits, the interim README and this entry. The user installed the GitHub
CLI, signed in, and chose the repository name and visibility.

**Commit:** `5a49d73`, "phase 0: remove simulation, move camera to cloud, explicit
reference point in georef", pushed to `origin/main`.

## V2 Phase 1: AU-AIR source, class mapping, Stage A edge, fixtures (10 December 2026)

### What was built

* **`src/edge/auair_source.py`** reads AU-AIR straight from the two zips (never
  unzipped) and yields one `AuairFrame` per frame, in time order. Each frame has:
  * real time, computed as session start + `ms`
  * telemetry: GPS, altitude in metres, heading in degrees, drone body roll and
    pitch, horizontal and vertical speed, and hovering/flying
  * the labelled boxes, or `None` when annotations are hidden (Stage B)

  JPEGs are decoded only when needed, at about 14 ms per frame.
* **`src/edge/class_mapping.py`** maps AU-AIR and COCO labels to our six types. A
  trailer box overlapping a truck box (IoU > 0.3) is dropped, so one vehicle isn't
  logged twice.
* **`src/edge/detector.py`** (rewritten):
  * `GroundTruthDetector` (Stage A) returns the labelled boxes with confidence 1.0.
  * `YoloDetector` (skeleton for Phase 4) uses the same mapping and reads only the
    image. The old simulated-detector and text-mode code was removed.
* **`src/edge/colour.py`:**
  * New `colour_for_box`: crop the box, use the upper half for people and the
    central part for vehicles, mark boxes under 20 px "unknown", and scale boxes
    to smaller images.
  * New `road_reference`, built from road-like pixels only.
  * The per-pixel colour loop is vectorised: same rules, much faster.
* **`src/edge/edge_runner.py`** (rewritten for AU-AIR frames):
  * Sends telemetry for every frame and one upload row per detection, with colour
    read from the real image.
  * `frame_step` is configurable.
  * The offline backup alarm is now an optional hook (see "Open questions").
* **`src/models.py`:** `Telemetry` gained the optional fields `body_roll_deg`,
  `body_pitch_deg`, `speed_mps` and `vertical_speed_mps`.
* **`config/settings.yaml`:**
  * camera set to 1920×1080
  * new `auair:` section (zip paths, primary/secondary session, placeholder pitch 60°)
  * new `edge:` section (frame step, colour rules)
* **`requirements-local.txt`** (renamed from `requirements-video.txt`): adds
  `opencv-python-headless`, installed in the local `.venv` only. Torch and
  ultralytics are added in Phase 4. `requirements.txt` is unchanged and stays light.
* **Fixture:** `tests/fixtures/auair_mini/` is 100 consecutive real frames from the
  primary session (09:18:09–09:18:28, 14–19 m, 92 person and 120 car boxes, some
  vans). It has the original annotation items and 640 px JPEGs, 2.05 MB in total,
  with a README giving the credit and licence (CC BY-NC-SA, shared alike). It is
  built by `scripts/make_auair_fixture.py`.

### Dataset facts checked (on the real files)

* **Frames:** 32,823 annotation items, every one with a matching image. The
  per-session counts match V2's table exactly.
* **Time:** `hour/min/sec` is constant within each session, and frames are
  200 ms apart (5 fps). Frame time = start + `ms` holds, and time strictly
  increases within each session.
* **Velocity and heading:** `linear_x / linear_y` are north / east. Their direction
  matches the GPS track within a median of 3.6° (primary) and 1.9° (secondary),
  and their speed matches GPS (≈2.1 vs 1.9 m/s). So the Bebop reports in a
  north-east-down frame, and yaw `angle_psi` is taken as compass heading
  (0 = north, clockwise). Phase 2's calibration double-checks the heading.
* **Repeated frame numbers** (see deviation V1-1).

### Stage A edge on the real sessions (full runs, ground-truth boxes)

| Session | Frames | Detections (rows) | Types | Colour "unknown" | Speed | Peak RAM |
|---|---|---|---|---|---|---|
| 20190829091111 (primary) | 2,592 | 6,300 | car 4,034 · person 2,085 · van 141 · bike 23 · truck 17 | 45% | 38 frames/s | 168 MB |
| 20190905142119 (secondary) | 2,962 | 17,528 | car 14,055 · truck 1,321 · van 1,306 · person 480 · bike 335 · bus 31 | 56% | 34 frames/s | 168 MB |

Speed includes decoding every 1920×1080 JPEG from the zip. That's 7–8× faster than
the 5 fps the drone records.

**Colour, as found on real footage.** Two problems showed up and were fixed. The
evidence came from contact sheets of real crops, checked by eye:
1. **Vehicle boxes include road and shadow at their edges,** which pulled the
   vote towards "grey" and kept confidence low. On the primary session only 6% of
   vehicle crops reached the 0.6 confidence threshold, and white cars were mostly
   called "grey". Using only the central 60% of the box (`vehicle_inner_frac`)
   raised this to 33%, and white cars read "white".
2. **The white-balance reference was sometimes grass.** In the secondary session
   the camera looks across a roundabout, so the bottom band is grass and bushes.
   The "road" reference was green, and correcting for it turned grey, silver and
   black cars "blue": 6,588 blue detections, only about 1 in 9 really blue in a
   spot check. The reference now uses only near-grey, road-like pixels in that
   band. With too few of them (9% of frames in the secondary session, 0% in the
   primary), colour is read without white balance. Blue fell to 802, grey rose to
   5,238, and a random spot check looks plausible.

**Remaining weakness:** 45–56% of detections are still "unknown". That's
deliberate: "unknown" rather than a guess. People are mostly read: 1,938 of 2,085
are dark or light in the primary session. Black cars tend to read "grey". Phase 5
measures colour stability properly.

**Primary-session numbers before and after the fixes:**

| | Unknown | Main colours |
|---|---|---|
| Before both fixes | 65% | grey 229, white 42 |
| After both fixes | 45% | white 1,220, grey 222 |

### Tests

* **New:** `test_auair_source.py` (12), `test_class_mapping.py` (25) and
  `test_edge_stage_a.py` (5). `test_colour.py` grew from 4 to 11, adding:
  * vectorised rules match the readable per-pixel rules
  * box crop on a frame, and scaling to a smaller image
  * tiny box → unknown
  * person uses the upper half
  * grass-bottom frame → no tint
  * red car in the road band ignored
* **Result:** 62 passed (with `test_camera` 5 and `test_georef` 4). No test reads
  the 2.3 GB zip; all use the 2 MB fixture.
* **Still waiting:** `test_formatting` (Phase 2, unchanged since Phase 0). Plain
  `pytest` stops at it.

### Deviations

| # | V2 says | Done | Why |
|---|---|---|---|
| V1-1 | §3: "Some sessions repeat frame indices. Drop duplicates." | Frames are identified by file name and ordered by time. Only exact duplicates (same name, or same time twice) are dropped; the real data has none. | The repeated indices are **not duplicates**. Four sessions (…091750, …103112, …112522, …150731) have a second segment named `_xx_` (5,972 frames) whose counter restarted about 1,067 s into the flight. Same number, but a different frame: different time, position, altitude and boxes. Dropping by index would discard 5,972 real frames. The primary and secondary sessions have no `_xx_` frames, so they are unaffected. |
| V1-2 | §4.1: `iter_frames(session, start_index, end_index, …)` | `start_index` / `end_index` are positions in time order (`seq`), not file-name numbers | File-name numbers repeat (V1-1). `AuairFrame` also carries `segment` and `seq`. |
| V1-3 | §4.2: colour from the box crop with a road reference = "median of the frame's lower band" | Vehicles: the central 60% of the box. Reference: median of **road-like (near-grey) pixels** in the lower band, or no white balance if there are too few | Both fixes come from real-footage evidence (see Colour above). Both are settings in `settings.yaml`. |
| V1-4 | §3 table: secondary session = "humans + bicycles" | Unchanged choice of session | Its labels are mostly vehicles: 14,055 cars, 480 people and 335 bikes. Worth knowing before Phase 3; see Open questions. |
| V1-5 | §4.2: `requirements-local.txt` holds torch + ultralytics | Created now (renamed from `requirements-video.txt`) with OpenCV only | OpenCV is needed now to read the images. Torch and ultralytics come in Phase 4. |

### Open questions for the user

* **Edge backup rule.** The old offline alarm ("anything in the restricted zone at
  night") needs zones, which V2 removes, and V2 doesn't define a replacement.
  `src/edge/backup_rule.py` still imports the deleted zones. Proposal for Phase 2:
  the edge raises an offline alarm when a person is within `protected_radius_m` of
  the flight start point, using the same camera maths as the cloud.
* **Secondary session.** It is vehicle-heavy, not person/bicycle-heavy (V1-4).
  Keep it, or choose another?

### AI usage

All Phase 1 code, tests, the fixture script and this entry were written by Claude
Code. The colour fixes (V1-3) came from Claude Code inspecting real crops.

## V2 Phase 2: camera-pitch calibration, movement relative to the flight start point, new events and alerts (10 December 2026)

Phase 1 was committed and pushed as `41712ef`. The user approved the edge backup rule
("Yes, use it") and asked for Phase 2 with `20190905142119` as the secondary session.

### What was built

| File | What it does |
|---|---|
| `src/cloud/calibration.py` | Links the labelled boxes into short tracks in the picture, keeps the *parked* ones (seen 10 s or more, the drone changed height by 1 m or more or moved 3 m or more), and for each candidate camera pitch projects them onto the ground and back. The pitch that keeps parked objects in place best wins. |
| `scripts/calibrate_pitch.py` | Runs that for both sessions and writes `config/auair_sessions.yaml` (flight start point, pitch, field of view), `data/runs/<session>/calibration.png` (3 panels: error per pitch, error per pitch and field of view, the parked tracks on the ground) and `calibration.json`. |
| `src/cloud/motion.py` | Movement without zones: smoothing, speed, compass direction, distance to the start point, and the events APPEARED, LEFT_VIEW, APPROACHING, MOVING_AWAY, STOPPED, LOITER. |
| `src/cloud/rules.py` | The V2 alert rules: PERSON_LOITER, VEHICLE_STOPPED_LONG, CLOSE_APPROACH, REPEAT_APPEARANCE, AFTER_HOURS_ACTIVITY, UNWATCHED_GAP, EDGE_BACKUP, with a 10-minute cooldown per rule and object. |
| `src/cloud/formatting.py` | Rewritten: the brief-style log lines and alert messages, with no zones. Inferred lines end "(not observed directly)". |
| `src/cloud/grouping.py` | Rewritten object IDs (see the deviations below). |
| `src/cloud/chain.py` | Edge rows to sightings, events and alerts in one call (used by the plot script now and by the pipeline in Phase 3). |
| `src/edge/backup_rule.py` | The approved offline alarm: a person within `protected_radius_m` (15 m) of the flight start point. It writes to a local file at once. |
| `scripts/plot_tracks.py` | Runs edge and cloud on both sessions and saves `data/runs/<session>/tracks.png`. |
| `src/models.py`, `src/config.py`, `config/settings.yaml` | Zones, landmarks, the simulated scenario and the night window were removed. Added: `motion:`, `after_hours:`, the new rule settings, and `get_auair_sessions()` / `session_config()`. |

### Calibration results (BUILD_SPEC_V2 4.3)

| Session | Pitch | Field of view | Parked tracks | Median error | Ground spread |
|---|---|---|---|---|---|
| 20190829091111 (primary) | **80°** | 80° | 4 | 15.6 px | 0.38 m |
| 20190905142119 (secondary) | **25°** | 80° | 54 | 12.9 px | 6.42 m |

- **Primary.** The camera looks almost straight down. The error curve is 75°: 17.2, 80°: 15.6,
  85°: 16.0 and 90°: 16.7 px, which is shallow. Only 4 tracks qualify, because the drone
  mostly hovers at constant height. Each track's own best pitch has a median of 75°.
- **Secondary.** An oblique view of a roundabout. The minimum is sharp: 20°: 15.0, 25°: 12.9,
  30°: 14.5 px.
  - **Horizon cross-check:** at 25° pitch and an 80° field of view, the horizon should sit
    about 7 px below the top of the picture, and the frames show it right at the top.
  - Parked tracks from every part of the flight give 20–35°. Around 14:26–14:29 the camera
    may be tilted a little steeper; one pitch is used for the whole session (see the
    known limits below).
- **Tests:** synthetic tracks made with a known pitch (25°, 40°, 60°, 80°) recover it within
  5° (`tests/test_calibration.py`).

### Results with the labelled boxes (Stage A preview, `scripts/plot_tracks.py`)

| | Primary | Secondary |
|---|---|---|
| Edge rows | 6,300 | 17,528 |
| Not placed: box cut off by the bottom edge | 208 | 279 |
| Not placed: more than 150 m from the drone | 0 | 5,611 (32%) |
| Not placed: far too wide on the ground for its type | 41 | 785 |
| Sightings | 5,798 | 9,626 |
| Objects (IDs) | 19 | 79 |
| APPEARED / LEFT_VIEW | 66 / 66 | 440 / 440 |
| APPROACHING / MOVING_AWAY | 12 / 19 | 247 / 250 |
| STOPPED / LOITER | 44 / 2 | 23 / 0 |
| Alerts | CLOSE_APPROACH 15, AFTER_HOURS_ACTIVITY 16, REPEAT_APPEARANCE 14, EDGE_BACKUP 6, UNWATCHED_GAP 3, PERSON_LOITER 1 | REPEAT_APPEARANCE 68 |
| Edge alarms | 6 | 0 |

**Spot checks.** Random events were cut out of the real frames and compared by eye.
- **Primary:** 5 of 6 events were plausible:
  - parked cars "stopped"
  - a person walking past the lot
  - a person standing
  The sixth, "grey car coming towards the start point", came from one label box drawn
  around several parked cars. This led to the ground-size check below.
- **Secondary, first round:** 3 of 6 trend events were wrong (two ID jumps between
  look-alike cars, one from a cut-off box). This led to the grouping changes below.
- **Secondary, second round:** 5 of 6 were right in direction and type. One "van moving
  away N at 22 km/h" may still be a jump between two vans in the same lot.

`tracks.png`:
- **Primary:** it looks right. Parked cars sit in the lot east of the start point,
  traffic runs on the road to the north-west, and people are near the start point.
- **Secondary:** the paths follow the roads and the roundabout, but positions far from the
  drone (beyond about 80 m) jitter by several metres. With a 25° camera, one pixel there
  covers well over a metre of ground.

### Deviations (V2-2-x)

1. **Pitch range 10–90° instead of 45–90°.** The secondary camera is clearly at about 25°:
   the horizon is visible at the top of the frame, and 25° has the lowest error. The paper's
   45–90° does not cover it.
2. **Reprojection error in pixels instead of spread in metres.** The spread in metres is
   smaller for steep pitches and narrow fields of view simply because everything shrinks,
   so it always preferred 90° and a 70° field of view. The pixel error has no such bias.
3. **Field of view kept at 80°.** Changing it moves the error by about 1 px, so it cannot
   be measured from this data. It changes only if another value cuts the error by 15% or
   more. An altitude-offset test (-6 to +8 m) also did not help (the error stayed at about
   12.8 px).
4. **Thresholds that grow with distance.** A stop counts if the object stays within
   `max(2 m, 6% of its distance)`. A trend counts if the distance changes by
   `max(5 m, 10% of its distance)`. Far positions are less precise, so fixed thresholds
   produced false trends far away. The distance to the start point stands in for the
   distance to the drone.
5. **Grouping (object IDs), after the first spot checks:**
   - linking window 3 s, down from 30 s
   - "unknown" colour counts as no evidence; a track's colour is the majority vote of its
     known colours
   - an ID is re-used only after 10 s out of view, or when the move is physically possible
   - "possible" uses the object's speed over about 1 s plus 3 m/s² of acceleration, capped
     at the type's top speed, plus 2 m + 6% of the distance for position noise
   - boxes are not placed when they are:
     - more than 150 m from the drone
     - cut off by the bottom edge (within 8 px)
     - far too wide on the ground for their type (one label box around several cars was
       seen); limits: person and bike 5 m, car 12 m, van 14 m, truck and bus 30 m
6. **After-hours window 09:15–09:20** ("demo after-hours window"). The spec's example
   09:30–10:00 falls outside both sessions, so the rule could never be shown.
   - It covers part of the primary flight and none of the secondary.
   - It is a setting (`after_hours:` in `settings.yaml`), and the dashboard will label it
     clearly.
7. **UNWATCHED_GAP** uses gaps between frames only, of 20 s or more. AU-AIR has no
   "camera pointed elsewhere" signal.
8. **Edge backup rule:** a person within 15 m of the flight start point, as approved by
   the user.
9. **Settings removed:** `scenario`, `drone`, the simulated `detector`, `night_window`,
   `events`, `text_mode`, and the zone coverage keys. `display_names` is now empty.
10. **`matplotlib`** was added to `requirements-local.txt` only, for the evidence plots.

### Known limits found in this phase

- AU-AIR labels are sometimes missing: a parked car and a person without a box were
  seen. In Stage A those objects simply do not exist.
- 32% of secondary rows are more than 150 m from the drone and are not placed. Positions
  at 80–150 m are noisy (several metres), so far objects produce some false
  APPROACHING/MOVING_AWAY pairs.
- The secondary camera may change angle during the flight. A single pitch is used.
- The primary calibration rests on only 4 parked tracks: the drone mostly hovers at one
  height.
- Not yet adapted, until Phases 3 and 7: `src/cloud/coverage.py`,
  `src/cloud/frame_index.py`, `src/cloud/pipeline.py`, `src/cloud/db.py`, the agents, the
  dashboard and `scripts/run_pipeline.py`. They still import the removed zones and do
  not run.
  - `src/cloud/events.py` (zone events) is replaced by `motion.py` and will be deleted
    in Phase 3, with the user's OK.

### Tests

There are 125 tests and all pass. Plain `pytest` now runs the whole suite.

New tests:
- `test_motion.py`: 22
- `test_rules.py`: 14
- `test_calibration.py`: 8
- `test_grouping.py`: 10, including two on the real 100-frame fixture
- `test_backup_rule.py`: 3

Changed tests:
- `test_formatting.py` was rewritten (6).
- In `test_georef.py`, one test of the removed landmark feature was replaced.

### AI usage

All Phase 2 code, tests, plots and this entry were written by Claude Code. The calibration
method changes and the grouping fixes came from Claude Code checking results against the
real frames (overview images, horizon check, random event spot checks).

## V2 Phase 3: Stage A full runs on both sessions (10 December 2026)

Phase 2 was committed and pushed as `91da0b3`.

### What was built

| File | What it does |
|---|---|
| `scripts/run_auair.py` | The runner from BUILD_SPEC_V2 4.6: `--session`, `--stage A` (`B` and `--compare` stop with a message until Phases 4 and 5), `--max-frames`, `--no-thumbs`, `--log N`. |
| `src/cloud/pipeline.py` | Rewritten. `run_session(session, stage)` runs the edge, the chain (`chain.py`) and coverage, then writes the run folder `data/runs/<session>/A_annotated/`. |
| `src/cloud/coverage.py` | Rewritten without zones. For each stretch of frames where the drone barely moves (less than 2 m, 5° or 2 m of height), it stores the patch of ground in view as a polygon (`footprint_wkt`) plus its centre. Frames more than 1 s apart leave a real gap. `CoverageIndex.was_watched(x, y, t)` answers "was this spot in view at time t?". |
| `src/cloud/db.py` | The coverage table now has `footprint_wkt`, `centre_x_m` and `centre_y_m` instead of `zones_covered`. Otherwise it is the same schema: sightings, coverage, alerts, meta. |
| `src/cloud/derived.py` | New. Recomputes movement and events from a run database, plus the drone track and the thumbnail list, cached per database. The chain now rounds positions to the millimetre the database stores, so recomputed events are identical to the run's (tested). |
| `src/cloud/frame_index.py` | Rewritten without zones. Describes frames relative to the start point, e.g. "Frame 0 (09:18:09): drone flying at 19 m height, 5 m N of the start point, heading NE. Seen: White car 12 m NE of the start point; …". It links each frame to its thumbnail. |
| `src/cloud/thumbnails.py` | New. 320 px JPEGs with coloured boxes and object IDs, and grey boxes for objects that were not placed. Frames are picked in this order until the 10 MB budget is used: alerts, then events, then one every 5 s. |
| `src/edge/backup_rule.py` | Changed: the cooldown is now per object type only (see the deviations). |

Each run folder holds:
- `cloud.db`
- `track.json` (the drone position per frame)
- `report.json`
- `edge_alarms.jsonl`
- `thumbs/*.jpg` and `thumbs/index.json`

### Results (Stage A, the dataset's labelled boxes)

| | 20190829091111 (primary) | 20190905142119 (secondary) |
|---|---|---|
| Real time span | 09:11:42 – 09:23:32 | 14:22:21 – 14:33:28 |
| Frames processed | 2,592 (14 gaps, longest 52.4 s) | 2,962 (15 gaps, longest 13.4 s) |
| Labelled boxes | 6,300; colour unknown 45% | 17,528; colour unknown 56% |
| Not placed | 208 cut off by the frame edge, 41 too wide for their type | 279 cut off, 5,611 more than 150 m away, 785 too wide, 2 above the horizon |
| Objects (IDs) | 19 (car 13, person 3, van 2, truck 1) | 79 (car 45, truck 17, van 9, person 5, bike 3) |
| Events | 209: APPEARED 66, LEFT_VIEW 66, STOPPED 44, MOVING_AWAY 19, APPROACHING 12, LOITER 2 | 1,400: APPEARED 440, LEFT_VIEW 440, MOVING_AWAY 250, APPROACHING 247, STOPPED 23 |
| Alerts | 51: AFTER_HOURS_ACTIVITY 16, CLOSE_APPROACH 15, REPEAT_APPEARANCE 14, UNWATCHED_GAP 3, EDGE_BACKUP 2, PERSON_LOITER 1 | 68: REPEAT_APPEARANCE 68 |
| Thumbnails | 243 (2.3 MB) | 785 (10.0 MB; 167 periodic ones skipped at the budget) |
| Speed | edge 80 frames/s, cloud 0.7 s, total 36 s | edge 82 frames/s, cloud 1.2 s, total 44 s |

- **Size:** `data/runs/` is 17 MB, under the 60 MB limit in V2 §12.4.
- **Reproducible:** running it twice gives identical numbers.

### Review findings (checked against the footage before showing the user)

**Primary: the log reads sensibly.**
- People stand near the building next to the start point (CLOSE_APPROACH, EDGE_BACKUP and one PERSON_LOITER), and parked cars in the lot get STOPPED events.
- Thumbnails of the first 20 alerts were checked by eye, and boxes and IDs sit on the right objects.
- Weak spots:
  - Parked cars drift in and out of view, so one parked car produces several short "stopped for 15 s" events and a "seen again" alert.
  - A few look-alike cars (several white cars, many "colour unknown" cars) swap IDs. That gives lines such as "White car #2 moved further from the start point between 09:16 and 09:16 (3 m -> 18 m) (not observed directly)" and one false "coming towards the start point … 21 km/h" for a parked car.

**Secondary: REPEAT_APPEARANCE is not meaningful on a busy road.**
- All 68 alerts are on different IDs (one per ID, because of the cooldown).
- An ID is type + colour + a number. On a roundabout, "grey car #2" is reused by many different grey cars over the 11 minutes, so "seen again" there mostly means "another grey car". This is a limit of the type + colour identity the brief asks for, and it is left for the user to decide (see the report).

### Deviations (V2-3-x)

1. **Edge alarm cooldown per object type**, not per type + colour. The edge has no object IDs and its single-frame colour reading flips (dark / light / unknown), so one person raised three critical alarms in 11 s. Now: one alarm per type per `edge_alarm_cooldown_s` (600 s). The primary went from 6 edge alarms to 2.
2. **Thumbnail budget of 10 MB per run** (`runs.thumbs_max_mb`). The spec asks for under ~15 MB per run. The lower figure leaves room for the Stage B runs within the 60 MB `data/runs/` limit.
3. **Coverage frame gap of 1 s** (was 15 s in the simulation). AU-AIR frames are 0.2 s apart, and longer gaps are real missing footage.
4. **Events come from a replay of the whole flight.** Movement uses a centred 2 s smoothing window, so on a live drone each event would be known about 1 s after its timestamp. Alerts are stored in the database at the time their condition was met.
5. **The investigator's recommendations and the run summary** (BUILD_SPEC_V2 §7) are added in Phase 7, with the agents. The `recommendation` column stays empty until then.

### Not yet adapted (Phase 7)

- The agents (`src/agent/*`) and the dashboard (`src/app/streamlit_app.py`) still import the removed zones and the old `src/cloud/events.py`.
- `src/cloud/events.py` and the old `scripts/run_pipeline.py` are replaced by `motion.py` and `run_auair.py`. They are kept until the user agrees to delete them.

### Tests

There are 131 tests and all pass. `tests/test_pipeline.py` is new (6 tests). It covers a whole run on the 100-frame fixture in a temporary folder:
- all the run files are written
- the database matches the report
- events recomputed from the database match the run
- coverage footprints answer "was this spot watched?"
- the frame lookup and its descriptions, with thumbnails
- object matching

`test_backup_rule.py` was updated for the per-type cooldown.

### AI usage

All Phase 3 code, tests, runs and this entry were written by Claude Code. The review
findings came from Claude Code reading both event logs in full and checking alert
thumbnails against the footage.

**User decision after the Phase 3 review (10 December 2026):** keep REPEAT_APPEARANCE as
it is ("Keep as is"). On the busy secondary session it mostly flags another vehicle of the
same type and colour. This is a known limit of the type + colour identity, to be explained
in the README and the dashboard.

## V2 Phase 4: Stage B, YOLO on the GPU (10 December 2026)

Phase 3 was committed and pushed as `39fbe09`.

### Setup

- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB), driver 591.44 (CUDA 13.1). Python is 3.13.6.
- **Installed into `.venv` only:**
  - `torch 2.14.1+cu130` and `torchvision` (from the PyTorch CUDA 13.0 index, about 2 GB)
  - `ultralytics 8.4.231`
  `requirements-local.txt` and the README give the install order: CUDA torch first. `requirements.txt`, used by the dashboard, is unchanged.
- **Model:** the Ultralytics docs (checked 10 December 2026) name **YOLO26** as the current release, so the detector uses **`yolo26n.pt`** (nano, pre-trained on COCO). It runs in its default mode with NMS, at IoU 0.5 and minimum confidence 0.30, as the spec asks.
  - The weights (5.3 MB) were downloaded by ultralytics from its official GitHub release into `models/`, which git ignores (`*.pt`).
  - There is no fine-tuning.
- **OpenCV:** ultralytics also installs `opencv-python 5.1`, which shadows the project's `opencv-python-headless 4.14`. Stage A was re-run with it and gave identical detections, objects, events and alerts. Only the JPEG sizes of the thumbnails changed slightly.

### What was built

| File | What it does |
|---|---|
| `src/edge/detector.py` | `YoloDetector` finished, plus `yolo_from_settings()`. Device `auto`: uses the GPU when CUDA is available, otherwise the CPU, and says so in the run report. It reads only the image (frames come with `with_annotations=False`), maps COCO classes to our six types, and scales boxes back to the 1920 × 1080 frame. `detect_batch()` sends 8 frames per GPU call. |
| `src/edge/edge_runner.py` | Sends frames to a detector in batches when it supports `detect_batch`. Stage A behaves as before. |
| `src/cloud/pipeline.py`, `scripts/run_auair.py` | `--stage B` writes `data/runs/<session>/B_yolo/`. The report adds the detector, weights, device and settings. |
| `config/settings.yaml` | New `yolo:` section: weights, min_confidence 0.30, nms_iou 0.5, imgsz 640, batch_size 8, device auto. |
| `tests/test_yolo_detector.py` | 3 tests with a fake model (no GPU, weights or torch needed): class mapping and box scaling, an image is required, and the edge runner batches 20 frames as 8 + 8 + 4 and keeps time order. |

### Input size check (sample: every 20th frame of both sessions, 279 frames)

| imgsz | Speed (YOLO only) | IoU ≥ 0.5: recall / precision | Centre inside a labelled box: recall / precision |
|---|---|---|---|
| **640 (used)** | 200 frames/s | 0.14 / 0.27 | 0.32 / 0.60 |
| 960 | 107 frames/s | 0.17 / 0.26 | 0.37 / 0.58 |
| 1280 | 59 frames/s | 0.16 / 0.22 | 0.39 / 0.52 |

640 is kept. It is the model's standard size, the fastest, and has the best precision; larger sizes add little recall.

**Finding: AU-AIR's labelled boxes are loose.** Drawing YOLO's boxes and the labels on the same frames shows that the labels are often about twice the size of the object, especially in the oblique secondary view. YOLO's boxes are tight. A correct YOLO detection therefore often overlaps its label by less than IoU 0.5: the median best overlap is 0.2. The spec's IoU ≥ 0.5 measure understates YOLO, so Phase 5 will report it as required and also report the centre-inside-box match, with the reason.

Two consequences:
1. **Stage A positions are slightly biased.** The bottom of a loose label lies below where the object touches the ground, so Stage A places objects slightly closer to the drone than Stage B does. The pitch calibration (Phase 2) was fitted on these loose boxes.
2. **The "too wide for its type" check** removed 785 Stage A rows in the secondary but only 158 Stage B rows.

### Results (Stage B, YOLO26 nano on the raw frames)

| | 20190829091111 (primary) | 20190905142119 (secondary) |
|---|---|---|
| Frames processed | 2,592 | 2,962 |
| YOLO detections | 503 (car 470, person 31, truck 2); Stage A had 6,300 labels | 11,873 (car 9,239, truck 2,249, person 225, bus 156, bike 4); Stage A had 17,528 |
| Not placed | 4 cut off | 128 cut off, 2,012 too far, 158 too wide |
| Objects (IDs) | 7 (car 6, person 1) | 45 (car 27, truck 13, bus 3, person 2) |
| Events | 56: APPEARED 23, LEFT_VIEW 23, STOPPED 6, APPROACHING 2, MOVING_AWAY 2 | 850: APPEARED 259, LEFT_VIEW 259, MOVING_AWAY 159, APPROACHING 157, STOPPED 16 |
| Alerts | 19: CLOSE_APPROACH 6, AFTER_HOURS_ACTIVITY 6, UNWATCHED_GAP 3, REPEAT_APPEARANCE 3, EDGE_BACKUP 1 | 34: REPEAT_APPEARANCE 34 |
| Thumbnails | 157 (1.3 MB) | 647 (7.9 MB) |
| **Speed on the GPU** | edge **60.5 frames/s** (image decode + YOLO + colour), total 45 s | edge **55.3 frames/s**, total 60 s |

- **Real time:** the edge runs at 55–60 frames/s, more than 10 times faster than the footage's 5 frames/s. YOLO alone runs at about 200 frames/s in batches of 8.
- **Size:** `data/runs/` is 28 MB with both stages, under the 60 MB limit.

What the numbers and thumbnails show:
- **Straight-down view (primary):** YOLO finds very little. A COCO model is trained on side views, so cars from directly above and people seen from above are mostly missed (503 detections against 6,300 labels).
- **Oblique view (secondary):** it is much better (11,873 against 17,528).
- **No vans:** COCO has no "van" class, so vans come out as "car" or "truck".
- **False trucks:** roadside billboards ("TIL SALG" signs) are sometimes detected as a truck or car.
- **Colours:** a dark car once got a "white" ID (car-white-2).
Phase 5 measures all of this properly.

### Deviations (V2-4-x)

1. **YOLO26 nano (`yolo26n.pt`)**, as "the current Ultralytics release" per the spec, checked in the docs.
2. **Python 3.13** in `.venv`, instead of the 3.11 assumed in BUILD_SPEC Section 0. CUDA torch 2.14.1 supports it.
3. **Input size 640** (the default), chosen after the sample check above.
4. **`opencv-python` 5.1 installed by ultralytics** alongside the pinned `opencv-python-headless` 4.14. Results did not change.

### Tests

There are 134 tests and all pass, including the 3 new `test_yolo_detector.py` tests. No test needs the GPU, the weights or the 2.3 GB dataset.

### AI usage

All Phase 4 code, tests, runs and this entry were written by Claude Code. The loose-label finding came from Claude Code drawing YOLO and labelled boxes on the same frames.

## V2 Phase 5: Stage B vs Stage A comparison (10 December 2026)

Phase 4 was committed and pushed as `dcbe6bd`.

### What was built

| File | What it does |
|---|---|
| `src/cloud/compare.py` | The four parts of BUILD_SPEC_V2 §5, plus a plain-English summary of each part built from the numbers (so it stays true after a re-run). It works only from the two run folders: no dataset, no GPU. |
| `src/cloud/pipeline.py` | Each run now also saves `edge_rows.csv.gz`: every uploaded box with its type, colour, confidence and the object ID the cloud gave it. This is 10–260 KB per run, and it lets the comparison and colour stability run without the dataset. Both stages were re-run, with unchanged results. |
| `scripts/run_auair.py --compare` | Writes `data/runs/<session>/comparison.md` and `comparison.json`, and prints the summaries. |
| `tests/test_compare.py` | 9 tests covering box matching (one-to-one, most confident first, the type rule, IoU vs centre), precision and recall by type and height, object matching per visit (found, split, missed; colour equal or unknown), and colour stability. The last test is a whole comparison on the fixture: a fake "YOLO" returns each label shrunk to half size, so the IoU rule finds 0% and the centre rule finds 100%. |

### How it measures (choices made here)

1. **Detector accuracy.** Matching is one-to-one per frame, most confident YOLO box first, and the type must be the same.
   - **IoU ≥ 0.5** is the spec's rule.
   - **Centre inside the label** is a second rule, needed because AU-AIR's labels are loose (Phase 4).
   - Both rules are also given with "any vehicle type counts", because COCO has no van class.
   - Results are given overall, by type, and by drone height (under 10 m, 10–20 m, over 20 m). Neither flight goes below 10 m, and the report says so.
2. **Object matching.** A Stage B object matches a Stage A object when they have the same type and an equal or unknown colour, are seen in the same frames, and are placed within max(5 m, 15% of the distance to the start point) of each other in at least 3 frames.
   - It is judged **per visit** (a stretch seen with no gap over 10 s), because an ID is type + colour + a number and is re-used for a look-alike on a later visit, in both stages.
   - Judged per whole object, the secondary showed 46 of 79 objects "split"; per visit this drops to 38, with 86 of 440 visits split.
3. **Colour stability.** For each object, the share of its detections with its most common colour, both with and without the "unknown" readings.
4. **Ground positions.** The parked-object spread from the calibration, plus how far apart the two stages place the same object, and whether Stage B places it farther from the drone.

### Results

| | 20190829091111 (primary, looking down) | 20190905142119 (secondary, slanted) |
|---|---|---|
| Labels / YOLO boxes | 6,300 / 503 | 17,528 / 11,873 |
| IoU ≥ 0.5 (spec): precision / recall | 77% / 6% | 28% / 19% |
| Centre inside label: precision / recall | 84% / 7% | 58% / 39% |
| Centre rule, any vehicle type: recall | 7% | 46% |
| Recall by type (centre rule) | cars 10%, people 1%, vans 0%, bikes 0% | cars 44%, trucks 42%, people 25%, buses 3%, bikes 1%, vans 0% |
| Recall by height (centre rule) | 10–20 m: 13%, over 20 m: 4% | 10–20 m: 48%, over 20 m: 35% |
| Stage A objects: found / split / missed by B | 6 / 4 / 9 | 20 / 38 / 21 |
| Visits: found / split / missed | 13 / 5 / 48 of 66 | 138 / 86 / 216 of 440 |
| B IDs matching no A object | 1 of 7 | 7 of 45 |
| Colour: median share of one colour (known readings only); share unknown | Stage A 69% (98%); 46% unknown | Stage A 65% (93%); 55% unknown |
| Parked-object spread (calibration) | 0.38 m | 6.42 m |
| Same object, A vs B gap; B farther from the drone by | 0.4 m; 0.1 m | 1.6 m; 1.1 m |

What the numbers say:
- **Looking straight down, YOLO is nearly blind.** A COCO model has not seen cars or people from above. When it does fire, it is usually right (84%).
- **In the slanted view it finds about 4 in 10 labelled objects** and is right 58% of the time.
  - Most wrong boxes are vans called trucks or buses, and roadside signs.
  - People are hard at any height: 1% looking down, 25% slanted.
- **Everything gets worse above 20 m,** where objects are smaller.
- **Colour is consistent when it is read,** but about half the readings are "unknown" and many vehicles share a colour, so type + colour is a weak identity.
- **Stage B places objects slightly farther from the drone**, as expected from tight boxes against loose labels.

### Deviations (V2-5-x)

1. **A second match rule (centre inside the label)** next to the spec's IoU ≥ 0.5, because the labels are loose. Both are reported, with the spec's rule first.
2. **"Any vehicle type counts" rows**, because COCO has no van class.
3. **Object matching per visit**, as explained above. Whole-object counts are still reported.
4. **A few sentences per metric** where the spec asks for one: the detector part needs one each for overall, type and height.

### Tests

There are 143 tests and all pass, including the 9 new comparison tests.

### AI usage

All Phase 5 code, tests and this entry were written by Claude Code. The per-visit matching and the second match rule came from Claude Code checking the first results against how IDs are formed and against the loose labels found in Phase 4.

## V2 Phase 6: tests against AU-AIR (10 December 2026)

Phase 5 was committed and pushed as `c75c023`.

Most of BUILD_SPEC_V2 §8 was already written alongside Phases 1–5. This phase checked the spec's list item by item and filled the gaps.

| Spec test | State |
|---|---|
| `test_auair_source.py` | present (12): the key typos, mm→m, rad→deg, time = start + ms, duplicates dropped, `with_annotations=False` |
| `test_class_mapping.py` | present (25) |
| `test_grouping.py` | present (10), including the fixture: a car keeps one ID; no ID appears twice in one frame |
| `test_motion.py` | present (22): one APPROACHING, ±1 m jitter, a 70 s person giving STOPPED + LOITER, gap → LEFT_VIEW + APPEARED, compass, speed |
| `test_rules.py` | present (14): all six rules, plus EDGE_BACKUP and the cooldown |
| `test_pipeline_stage_a.py` | **renamed** from `test_pipeline.py`. **Added:** the committed demo runs in `data/runs/` stay byte-for-byte untouched (7 tests) |
| `test_detector_eval.py` | **new** (12). IoU by hand (4 cases), the inclusive 0.5 threshold, height bands, no division by zero, and precision/recall over several frames by hand. The matching tests moved here from `test_compare.py` |
| `test_compare.py` | present (5): A-vs-B object matching per visit, colour stability, and the whole comparison on the fixture |
| `test_calibration.py` | present (8): a known pitch of 25/40/60/80° is recovered within 5° |
| `test_camera`, `test_georef`, `test_colour`, `test_formatting` | kept and updated |
| Stage B | the detector is mocked (`test_yolo_detector.py`, 3, plus the half-size fake in `test_compare.py`); no GPU or weights in tests |
| `test_agent_tools.py`, `test_agent_fallback.py` | **moved to Phase 7** (see the deviation) |

Also added:
- **`tests/conftest.py` guard:** any test that tries to open the real `auair2019data.zip` or `auair2019annotations.zip` fails at once (`test_test_guard.py` proves it). "No test touches the 2.3 GB zip" is therefore enforced, not just intended.
- **`test_coverage.py` (4):**
  - hovering frames merge into one footprint
  - moving 5 m, turning 30° or climbing 5 m starts a new interval with no hole
  - a 5 s frame gap is a real gap
  - `was_watched` and `watched_seconds` by place and time
- **`test_uploader.py` (2):**
  - an outage queues rows and sends them in one late batch, in order, with the right waiting times and nothing lost
  - on the fixture, a 40-frame outage gives exactly the same sightings and events as no outage

**Result:** 159 tests pass, none are skipped or expected to fail, and the suite takes about 5 seconds.

### Deviation (V2-6-1)

**The agent tests are moved to Phase 7.** `test_agent_tools.py` and `test_agent_fallback.py` test the agents' tools and the offline answers to the suggested questions, and the agents are rewritten in Phase 7 (they still use the removed zones). The tests will be written with them, against the fixture database, with `llm.py` mocked.

### AI usage

All Phase 6 tests and this entry were written by Claude Code.

## V2 Phase 7: dashboard (two pages) and agents (10 December 2026)

Phase 6 was committed and pushed as `d625a5a`.

**Deleted, with the user's OK ("Start, delete both"):**
- `src/cloud/events.py`: the zone-based events, replaced by `motion.py`
- `scripts/run_pipeline.py`: the simulated-night runner, replaced by `run_auair.py`

### What was built

| File | What it does |
|---|---|
| `src/agent/tools.py` | Rewritten. 10 read-only tools over one run database:<br>• `flight_overview`<br>• `list_objects`<br>• `get_events`: APPEARED / LEFT_VIEW / APPROACHING / MOVING_AWAY / STOPPED / LOITER, with `order_by` time, duration or distance<br>• `count_events`<br>• `get_alerts`<br>• `get_track`: position, distance, speed, direction<br>• `get_coverage`: footage gaps, and how long a ground spot was in view<br>• `frames`<br>• `describe_frame`<br>• `compare_stages` (new, spec §7): the Section 5 summary from `comparison.json`<br>Every result has `total_count` and lists are capped at 50. The zone tools are gone. Times are read on the flight's real date. |
| `src/agent/qa_agent.py` | Rewritten. The system prompt states that this is real footage of public roads with no zones, that positions are relative to the flight start point, which stage the data comes from, that IDs can be shared by look-alikes, and that the after-hours window is a demo.<br>The AI loop (Gemini tool calls, at most 6) is unchanged. The new offline router recognises the spec's questions and close variants. `suggested_questions(db)` adapts the clock times to each flight (09:xx for the primary, 14:xx for the secondary) and adds "How accurate was YOLO compared with the annotations?". |
| `src/agent/investigator.py` | Same logic, for high and critical alerts only, with new context and no zones:<br>• earlier visits, the longest stop, the closest distance<br>• footage gaps in the 5 minutes before<br>• other serious alerts within 2 minutes<br>Fixed action menu (e.g. "re-check the area around the flight start point with the drone", "extend hover over the object"). |
| `src/agent/summary.py` | One sentence per run, built from `flight_overview`, shown at the top of the Data log. |
| `scripts/run_auair.py` | Precomputes the recommendations and the summary after each run. `--refresh-ai` redoes only those for existing runs (e.g. after adding a Gemini key). |
| `src/app/streamlit_app.py` | Rewritten from scratch (717 → about 390 lines). Exactly two pages, Data log and Chatbot. Sidebar: flight, stage, the public-roads note and the dataset credit.<br>**Data log:** summary, filters (time, type, colour, event, moving/stopped), a one-line counts row, event log (newest first), alerts with the recommendation in an expander, the sightings table (stored columns, plus shaded "calculated" columns), frame lookup (by time or object, with thumbnails and one-click truck / person / car events), and three CSV downloads.<br>**Chatbot:** mode badge, suggested-question buttons, chat, and "How the agent got this" under each answer. |
| `src/config.py` | `CACHE_DIR` is now `data/ai_cache/` (committed, as the spec's deployment section asks). `RUNS_DIR` can be overridden with `DRONE_RUNS_DIR`. |
| `requirements.txt` | `plotly` removed (no longer used). The dashboard was checked to import with cv2, torch, ultralytics and matplotlib blocked, as on Streamlit Cloud. |

### Checks

- **Offline answers:** all 8 suggested questions get a correct answer in offline mode on all four runs (two flights × two stages).
- **Browser check:** the dashboard was run locally and clicked through in the browser on the primary (A) and the secondary (B). That covered both pages, the alert recommendation expanders, the frame lookup with thumbnails, the one-click truck events, and the chatbot with its tool trace. No errors were shown.
- **Two bugs found and fixed while doing this:**
  - a missing recommendation came back from pandas as NaN, which crashed the alerts section
  - the session role ("primary") was not shown
- **Deprecation:** Streamlit warned that `use_container_width` would be removed after 2025-12-31, so it was replaced by `width="stretch"`.

### Tests

**New tests:**

| File | Tests | What they cover |
|---|---|---|
| `test_agent_tools.py` | 11 | every tool returns serialisable JSON with `total_count`; no "zone" in any tool schema; filters, ordering and the cap; times; errors returned as data; coverage of a spot; `compare_stages` with and without a comparison |
| `test_agent_fallback.py` | 10 | every suggested question answered offline with the expected tool; answers match the data; the AI loop with a fake model (tools, then answer, with the system prompt checked); fallback when the AI fails; the 6-call budget; the investigator offline, with AI JSON and with invalid JSON; recommendations only for serious alerts; the summary and its cache |
| `test_dashboard.py` | 4 | Streamlit AppTest on the fixture runs: all sections; filters and stage switch; the one-click lookup; the chatbot offline with its trace |

**Shared setup and guards:**
- `conftest.py` builds one tiny runs folder from the fixture: Stage A, a half-size-label fake Stage B, the comparison, and the offline recommendations. It also hides any Gemini key, so no test can make a real AI call.
- The test that tracks the overview's `frames` field (renamed `frames_processed`) caught a crash in the trace summary.

**Result:** 184 tests pass.

### Deviations (V2-7-x)

1. **An eighth suggested question,** "How accurate was YOLO compared with the annotations?", for the new `compare_stages` tool. Clock times in the suggestions adapt to each flight, because the secondary flight is at 14:xx.
2. **The sightings table shows the newest 5,000 rows,** with a note. The full filtered set is in the CSV download, which keeps the page fast (the secondary has about 10,000 sightings).
3. **No Gemini key was available during the build.** The AI paths are tested with a fake model, and all precomputed recommendations and summaries are in offline mode. `--refresh-ai` upgrades them once a key is added.
4. **The "seen again" limit** (the user's decision to keep the rule, Phase 3) is explained on the Data log page and in the README.

### AI usage

All Phase 7 code, tests and this entry were written by Claude Code. The dashboard was checked by Claude Code driving it in the built-in browser.

## V2 Phase 8: README and final pass (10 December 2026)

Phase 7 was committed and pushed as `a224b33`.

### What was done

- **README rewritten end to end** for a non-developer:
  - what the project does, with an up-to-date flow diagram (Mermaid, rendered by GitHub)
  - the data and its credit
  - the headline results
  - every alert rule with its numbers
  - one-time laptop setup
  - redoing every step (tests, calibration, Stage A, Stage B, comparison, track plots, dashboard), with times and outputs
  - the optional Gemini key
  - putting the dashboard online (the Streamlit Cloud steps of V2 §12.5) and "How updates reach the live app"
  - the known limits
  - where things are
  - the phase and commit history

  The original V1 diagrams in `assets/` are kept and labelled as the earlier design.
- **README steps followed as written** in PowerShell: activating the environment, `pytest`, `run_auair.py --compare` and `--refresh-ai`, and the dashboard. All worked. Stage A and Stage B were run with the same commands earlier in this session (Phases 3–5).
  - A fallback was added for machines where PowerShell blocks the activation script.
- **The dataset links were dead.** `bozcani.github.io/AU-AIR-dataset.html`, `bozcani.github.io/auairdataset` and `github.com/bozcani/auairdataset` all return 404 (checked 10 December 2026).
  - The credit now points to the paper on arXiv (README, dashboard, fixture README, fixture script).
  - The README gives the authors' published Google Drive links for the two zips, marked as not re-checked: Drive blocks automated access.
  - The URL inside AU-AIR's own `annotations.json` is original data and was left unchanged.
- **Python version for deployment: 3.13** (deviation V2-8-1).
  - The spec says Python 3.11, but this machine only has Python 3.13, so 3.11 could not be tested.
  - A scan found no Python-3.12-only syntax. The one borderline f-string, in the investigator, was rewritten anyway.
  - The README tells the user to choose 3.13 on Streamlit Cloud, the tested version.
- **Small fixes:** a stale settings comment (the edge alarm cooldown is per object type).

### Acceptance checklist (BUILD_SPEC_V2 §11)

| Item | Result |
|---|---|
| No simulated data or simulation code; the deletion list is in BUILD_LOG | **Pass.** `src/sim/`, the scenario data, the text parser, the benchmark, zones and the property map were all removed (V2 Phase 0 list). The last two replaced files went in Phase 7. `git ls-files` shows none of them. |
| No zones, gates or property layout; movement relative to the flight start point; the public-roads note in the dashboard and README | **Pass.** The only remaining "zone" in code is a history sentence in `backup_rule.py`'s docstring. The note is in the dashboard sidebar and the README. |
| Stage A and Stage B runs for the primary and secondary sessions | **Pass.** `data/runs/<session>/A_annotated` and `B_yolo` exist for both. |
| `comparison.md` with precision/recall (overall, per type, per altitude band), downstream agreement, colour stability and position spread, each with a plain-English line | **Pass,** for both sessions. It also reports a centre-in-label rule (deviation V2-5-1). |
| Two pages, session and stage selector, real timestamps, brief-style logs and alerts, frame lookup with thumbnails, CSV downloads | **Pass.** Checked in the browser (Phase 7) and by `test_dashboard.py`. |
| The chatbot answers the suggested questions offline with a tool trace; with a Gemini key it uses the AI agent | **Offline: pass** (8 questions, on all four runs, plus tests). **AI mode: tested with a fake model only.** No key was available during the build, so a real Gemini call was never made. |
| `pytest` passes; no test touches the 2.3 GB zip | **Pass.** 184 tests. A guard in `conftest.py` makes any test that opens the real zips fail. |
| Git per §12: one commit per finished phase, pushed; no secrets, zips or `.venv`; repository under 100 MB; AU-AIR credited | **Pass.** Commits 5a49d73, 41712ef, 91da0b3, 39fbe09, dcbe6bd, c75c023, d625a5a and a224b33, plus this one. A safety check ran before each commit. The history is about 41 MB, and the largest tracked file is 1.6 MB. All required `.gitignore` entries are present. |

### Deviations from BUILD_SPEC_V2, all phases (details in each phase)

| ID | What | Why |
|---|---|---|
| V1-1 | AU-AIR `_xx_` segments are kept (not treated as duplicates) | they are continuation segments with new content |
| V2-2-1 | Pitch range 10–90°, not 45–90° | the secondary camera is at about 25° |
| V2-2-2 | Reprojection error in pixels, not spread in metres | the metres measure is biased towards steep pitch |
| V2-2-3 | Field of view kept at 80° | it cannot be measured from this data |
| V2-2-4 | Stop and trend thresholds grow with distance | far positions are less precise |
| V2-2-5 | Grouping changes | link window 3 s, unknown colour counts as no evidence, physically possible moves only, and boxes not placed when cut off, too far or too wide |
| V2-2-6 | After-hours window 09:15–09:20 (demo) | the spec's example covers neither session |
| V2-2-7 | UNWATCHED_GAP from gaps between frames only | AU-AIR has no "looking elsewhere" signal |
| V2-2-8 | Edge backup rule: a person within 15 m of the start point | approved by the user (no zones) |
| V2-3-1 | Edge alarm cooldown per object type | colour flips gave 3 alarms for one person |
| V2-3-2 | Thumbnail budget 10 MB per run | keeps both stages under the 60 MB limit |
| V2-3-3 | Coverage frame gap 1 s | AU-AIR frames are 0.2 s apart |
| V2-3-4 | Events from a replay of the whole flight | centred smoothing means about 1 s delay on a live drone |
| V2-4-1 | YOLO26 nano | "the current Ultralytics release" in the spec |
| V2-4-2 | Python 3.13 locally | CUDA torch supports it, and it is the installed version |
| V2-4-3 | Input size 640 | sample check: larger sizes add little recall |
| V2-4-4 | `opencv-python` 5.1 installed alongside `opencv-python-headless` | pulled in by ultralytics; results unchanged |
| V2-5-1 | A centre-in-label match rule next to IoU ≥ 0.5 | AU-AIR's labels are loose |
| V2-5-2 | "Any vehicle type" rows | COCO has no van class |
| V2-5-3 | Object matching per visit | IDs are re-used by look-alikes |
| V2-6-1 | Agent tests written in Phase 7 | the agents were rebuilt there |
| V2-7-1 | An eighth suggested question (YOLO accuracy); times adapt to each flight | needed for `compare_stages`; the secondary flight is at 14:xx |
| V2-7-2 | Sightings table shows the newest 5,000 rows (CSV has all) | keeps the page fast |
| V2-7-3 | AI paths tested with a fake model; precomputed AI output in offline mode | no Gemini key was available |
| V2-8-1 | Deploy on Python 3.13, not 3.11 | 3.11 could not be tested here |

**User decisions recorded during the build:**
- the repository is public
- the edge backup rule (V2-2-8)
- "seen again" kept as it is, with the limit explained (after Phase 3)
- the two replaced files deleted (Phase 7)

### What is left for the user

1. **Optional:** add a Gemini key (README, "Use the AI"), then run `--refresh-ai` for both stages and let Claude Code commit the result.
2. **Put the dashboard online** with the four steps in the README (Streamlit Community Cloud, Python 3.13).
3. **If the Google Drive links for the dataset stop working,** the dataset must be found through the paper's authors. The committed results do not need it.

### Tests

There are 184 tests, all passing.

### AI usage

All V2 code, tests, runs, documents and this log were written by Claude Code (Anthropic), working from `BUILD_SPEC_V2.md`. It checked its own results against the real footage: overview images, horizon checks, event spot checks, YOLO-vs-label overlays and the dashboard in a browser. Decisions that were the user's (listed above) were asked for and recorded.

**Phase 8 was committed and pushed as `7b85515`** (recorded here in a final small commit, V2 §12.2 step 6).

## Deployment (10 December 2026)

At the user's request ("deploy on streamlit as well"), the dashboard was deployed to Streamlit Community Cloud through the user's Chrome.
- **Who did what:** the user signed in with GitHub and accepted Streamlit's terms themselves. Claude Code then created the app.
- **Settings:**
  - repository `dipanshuagrawal987/drone-security-agent`, branch `main`, main file `src/app/streamlit_app.py`
  - Python 3.13 (Streamlit Cloud's default was 3.14)
  - no secrets, so the app runs in offline mode
- **Address:** <https://drone-security-agent-auair.streamlit.app>. `drone-security-agent` and `drone-security-analyst` were already taken.
- **Build:** the log shows Python 3.13.18, Streamlit 1.68.0 (the same as locally), dependencies installed in seconds, and the server started. There were no errors.
- **Checked live:**
  - Data log on the primary (A) and the secondary (B), with all six sections
  - Chatbot ("How accurate was YOLO…" answered from `comparison.json`)
  - frame lookup: "Show all truck events" with 3 thumbnails loaded at 320×180
  - no exceptions on any page

## Gemini key added (10 December 2026)

The user created a Gemini API key. They pasted it into the chat for the laptop's `.streamlit/secrets.toml`; Claude Code wrote it there.
- The file is git-ignored. Before committing, a scan confirmed the key is in no committed file: not the code, not the 36 cached AI answers in `data/ai_cache/`, not the run databases.
- The key was not entered into any website.

**What changed:**
- **AI output:** all 8 high/critical alert recommendations and all 4 flight summaries were regenerated with Gemini (`--refresh-ai` for both stages) and committed with the runs. The AI's recommendations were read before committing. They cite the footage gaps before an alert, the person's repeated visits and distances, and use only the fixed action menu.
- **Free-tier limits found:** 20 requests per day per model (`generate_content_free_tier_requests`).
  - The original fallback `gemini-flash-latest` does not exist (404).
  - `gemini-2.5-flash` is retired for new keys (404).
  - The fallback list is now `gemini-3.8-flash` → 3.7 → 3.6 → 3.5 Flash → 3.5 Flash-Lite.
  - A "per day" 429 error now skips straight to the next model instead of retrying.
  - The batch precompute waits up to 90 s for a rate-limit slot (the live chatbot keeps 10 s).
  - `--refresh-ai` now redoes only the offline answers and keeps those the AI already wrote (`force=True` redoes all).
- **Dashboard:** the AI client now looks for the key again whenever it has none, so a key added in Streamlit Cloud's Secrets is picked up without restarting the app.
- **Known limit, added to the README:** the small free daily quota. When it runs out, the chatbot answers in offline mode and says so.

**Tests:** all pass. Tests still never see a key (`conftest.py`).

**Live app in AI mode (10 December 2026).**
- **Key added:** the user pasted the key into the app's Secrets on Streamlit Cloud. Claude Code put the line on the clipboard and focused the box, then cleared the clipboard afterwards.
- **Reboot needed:** the saved secret was checked by format and length only. The running app did not pick it up until it was rebooted (**⋮ → Reboot**): Streamlit reads secrets at start-up. The README says so.
- **Checked after the reboot:**
  - the Chatbot badge shows "AI agent (Gemini)"
  - "Which person stood still the longest?" was answered correctly by Gemini, with the inferred and the observed stop kept apart
  - no errors

  The answer took about 40 s, because today's daily quota on the Flash models is used up and the app falls through to Flash-Lite. It is quicker once the quota resets.

## V3 Phase 1: telemetry CSV, FolderSource, export_test_input (11 December 2026)

V3 (`BUILD_SPEC_V3.md`) adds a "frames + telemetry in, analysis out" journey on top of V2. The last V2 commit was `ea9c066`.

### What was built

| File | What it does |
|---|---|
| `src/edge/telemetry_csv.py` | Reads and checks `telemetry.csv` before any processing, with plain-English errors:<br>• required columns<br>• ISO times that strictly increase<br>• GPS in range (and not 0,0)<br>• altitude 0–500 m; millimetres are detected and named<br>• heading 0–360, pitch 0–90<br>• every row has a frame and every frame has a row<br>Frames without a row covering less than 1 s in total are interpolated from their neighbours, with a warning; more is an error. `summary()` gives the console summary (frames, duration, frame rate, altitude and heading ranges, start and end). `write_telemetry()` writes full precision, so a file reads back exactly. |
| `src/edge/folder_source.py` | `FolderSource`: the edge's frame source for a folder. It yields the same `AuairFrame` objects as the AU-AIR source, with `gt_boxes=None`, and reads only the JPEGs and the validated telemetry, never AU-AIR annotations. Camera pitch comes from the CSV if given; else, for AU-AIR file names, the session's calibrated pitch; else the settings default. Its source is recorded. Hovering/flying comes from consecutive GPS positions. |
| `scripts/export_test_input.py` | Copies one window of an AU-AIR flight into `<out>/frames/` (original names) and writes `<out>/telemetry.csv` with only image_name, time, lat, lon, altitude_m and heading_deg. It reads frames with `with_annotations=False`, so the boxes are not even loaded. `--list` shows every session with its gap-free windows of 60 s or more. |
| `.gitignore` | `test_inputs/` is ignored. |

**Demo input exported:** `--session 20190829091111 --start 1900 --seconds 60 --out test_inputs/gate_demo` gave 176 frames, 09:20:05–09:21:05, 12.7 MB. There are 176 frames rather than 300 because the real flight has a 26 s gap in the footage at 09:20:37. The spec's window was kept; the gap is shown, not hidden.

### Tests

There are 19 new tests:
- `test_telemetry_csv.py` (11): a valid file; missing rows over 1 s; short gaps interpolated; a row without a frame; non-increasing time; millimetre altitude; 3 bad GPS cases; a missing column; exact round trip.
- `test_folder_source.py` (5): frames matched by name and order; the edge runs on a folder while `open` and `zipfile` are patched to fail on "annotations"; pitch from the calibration or from the CSV; session names.
- `test_export_test_input.py` (3): frames and CSV only, copies unchanged, the output loads as valid input; no box or class data anywhere; the window listing.

All tests pass.

### AI usage

All V3 code and tests were written by Claude Code.

## V3 Phase 2: run_folder.py, the edge run and the run package (11 December 2026)

Phase 1 was committed and pushed as `9756f4c`.

| File | What it does |
|---|---|
| `scripts/run_folder.py` | Five filmed-style steps: validate, edge sensing, Gemini (Phase 3), write the package, push (Phase 4). Each step has a header, a progress bar during sensing and a ✔/⚠/✘ result line, and the run ends in a "Result" box. Options: `--name`, `--max-frames`, `--no-describe`, `--no-push`, `--describe-only`, `--push-only`. An existing run name is refused rather than overwritten. |
| `src/edge/folder_run.py` | The testable core: `validate` (prints the summary, including the longest frame gap) and `sense`. `sense` runs the existing `run_edge` with the Stage B `YoloDetector`, the backup rule and `FolderSource`, then writes the package files. It also has `write_manifest`, `check_size` and the naming. The detector is warmed up once before timing, so the speed shown is the steady GPU speed. |
| `src/edge/upload_package.py` | Writes `edge_rows.csv.gz` with raw facts only, no object IDs, at full precision; the normalised `telemetry.csv` with the camera pitch actually used filled in; and thumbnails with the YOLO boxes labelled only with type and confidence (at most 120, 320 px, with `thumbs/index.json`). |
| `src/cloud/uploads.py` | The cloud-side reader: no OpenCV, so it runs on Streamlit Cloud. `list_runs` (newest first), `load_run` (edge rows joined with telemetry, plus alarms and descriptions), and `manifest_hash` (the cache key). |
| `src/tools/console.py` | Title, steps, progress bar, result box; UTF-8 on Windows terminals. |
| `config/settings.yaml` | New sections: `upload:` (app link, thumbnail cap and width, 10 MB package and 5 MB file limits) and `describe:` (Phase 3). |

**Decision:** the package also includes `edge_alarms.jsonl`, the alarms raised by the edge's offline backup rule. They are raw edge facts, and without them the cloud could not show EDGE_BACKUP alerts for uploaded runs.

**On the demo input:** 176 frames gave 42 detections (41 cars, 1 person) at **30 frames/s on the RTX 3050**. That includes reading the full-size JPEGs and the colour. The package was 0.4 MB with 31 thumbnails. YOLO finds few people looking straight down, as measured in V2 Phase 5.

**Tests:** 6 new tests in `test_run_folder.py`, using a stand-in detector built from the fixture's labels:
- the package's files and manifest, and the size check
- edge rows have no `object_id` column
- the cloud reader gives back exactly the rows and telemetry the edge produced
- run listing and hash, the thumbnail index, and the naming

All tests pass.

## V3 Phase 3: Gemini descriptions on the laptop (11 December 2026)

Phase 2 was committed and pushed as `bf8df3b`.

| File | What it does |
|---|---|
| `src/agent/describe.py` | **Keyframes:** frames where a type's count rises compared with the previous second, one per time bin across the run, at most `describe.max_calls` (8).<br>**Per keyframe:** the frame at 768 px with up to 12 detections numbered, plus the list "1: car (detector confidence 0.81)"; one Gemini call; JSON `{"items":[{"n","text"}]}`, one factual line per number, with no identities, plates or faces.<br>**`descriptions.json`:** `{row_id, frame_no, time, text, model}`, keyed by the edge row_id.<br>**Saved in the package:** the numbered keyframes in `keyframes/` and a 160 px crop per described detection in `crops/`. They prove what Gemini saw, and `--describe-only` can retry from the package alone, without the original frames.<br>**No key, quota out, or an unreadable answer:** those detections stay `"pending"` and the run is still pushed; `--describe-only` fills only what is pending. The manifest's `gemini` block is kept in step. |
| `src/agent/llm.py` | Accepts JPEG images in a user message (`images: [bytes]`). In the cache key each image is replaced by its SHA-256, so a repeated keyframe is free. The chatbot still sends text only. |
| `src/cloud/uploads.py` | `descriptions_by_object()` maps the row_id-keyed descriptions onto the cloud's object IDs (used in Phase 5). The manifest is optional when reading, because it is written last on the laptop. |
| `scripts/run_folder.py` | Step 3 passes the frames folder to `describe_run`. |

**Real run on the demo input** (`gate_demo`, not pushed yet): 8 keyframes, **13 detections described in 8 calls** by `gemini-3.5-flash-lite`. The main Flash models' daily quota had not reset yet; the fallback list handled it. Examples: "A white car parked in a parking lot.", "A silver car parked on the side of the road."
- **Gemini corrected YOLO.** At frame 76, YOLO labelled a white car cut off at the frame edge as "person". Gemini, shown the numbered box, described it as a white car.
- **Limit:** the real person in that frame was missed by YOLO, so Gemini never saw it. Gemini only describes what YOLO found.

**Tests:** 7 new tests in `test_descriptions.py`, with a fake model:
- counting new detections against the previous second
- keyframes capped and spread across the run
- descriptions, keyframes and crops written
- pending when the model fails, then a retry from the package alone
- no key gives all pending
- an unreadable answer stays pending
- row_id → object mapping

The stand-in detector (moved to `conftest.py`) now reports boxes in the pixels of the image actually read, like a real detector. All tests pass.

## V3 Phase 4: automatic, safe git push (11 December 2026)

Phase 3 was committed and pushed as `7d6f05b`.

`src/tools/git_push.py` (`push_run`) is called by `run_folder.py` at the end, or with `--push-only NAME`. It runs without Claude Code:
1. **Checks:**
   - git is installed
   - this is the project repository, on branch `main`, with remote `origin`
   - the run package exists
2. **Stages only `data/uploads/<name>/`**, then checks it:
   - total ≤ 10 MB, and no file over 5 MB
   - no secrets: `AIza…`, `api_key`, `GEMINI_API_KEY` with a value, `password`, `token`
   - gzip files are scanned after decompressing
   On a failure it unstages, explains and stops.
3. **Commits only that path** (`git commit -- <path>`), runs `git pull --rebase --autostash origin main`, then `git push origin main`. On a clash it aborts the rebase and explains. It never force-pushes and never changes git settings.

**Decisions:**
1. **Order:** the spec says pull, then commit, then push. Here it is commit (of the run path only), then pull --rebase, then push. Committing first means the rebase cannot lose the staged run, and the result is the same.
2. **Two extra guards**, so the tool can only ever publish the run:
   - it stops if anything else is already staged
   - it stops if the laptop has other commits not yet on GitHub (they would be pushed along)
3. **An unchanged run** that is pushed again reports "already on GitHub, unchanged: nothing to push".

**Real push of the test run:** `python scripts/run_folder.py --push-only gate_demo` → commit `c38b2a6`, "run: gate_demo (176 frames, 60.0 s)": 58 files, 0.9 MB, only under `data/uploads/gate_demo/`.

**Tests:** 7 new tests in `test_git_push.py`, against a temporary bare repository standing in for GitHub:
- only the run folder is pushed (an edited README and an untracked file are left alone)
- a secret blocks the push and unstages
- the size limit blocks it
- it catches up when "GitHub" moved on (rebased, nothing lost)
- it refuses when other files are staged, or local commits are waiting
- a wrong branch or a missing run is explained
- a spy confirms the only push is `push origin main`, with no force, no `add -A` and no `config`

All tests pass.

## V3 Phase 5: the dashboard reasons on uploaded runs (11 December 2026)

Phase 4 was committed and pushed as `4ab2a6a`. The real `gate_demo` run was pushed as `c38b2a6`.

| File | What it does |
|---|---|
| `src/cloud/reasoning.py` | `run_cloud(edge_rows, telemetry, settings) -> CloudDB`, the one copy of the cloud reasoning: positions, IDs, movement, events, alerts, coverage, the database and `track.json`. It maps descriptions to object IDs and keeps the in-memory result on the database (`db.chain`, `db.reason_seconds`). The origin defaults to the first telemetry row. The camera's field of view and **image size** come from the run, so frames of any size are placed correctly. |
| `src/cloud/pipeline.py` | `run_session` now calls `run_cloud`, so there is no duplicated logic. **Checked:** a fresh main-flight Stage A run gives exactly the committed 5,798 sightings and 51 alerts, and 209 events and 19 objects. |
| `src/app/streamlit_app.py` | **Sidebar:** "Runs: AU-AIR reference runs / Uploaded runs". Uploaded runs are listed newest first, with a **Check for new runs** button (clears the caches) and a note that this is a batch journey, not live.<br>**Uploaded runs:** `reason_uploaded` runs `run_cloud` on the package, cached per package hash (`st.cache_resource`). The page shows "Reasoned by this dashboard (the cloud side) in 0.1 s from 42 edge rows…", a **Run details** expander (the manifest: input files, frames, telemetry, camera, detector, device, speed, Gemini calls, app version), the event log with "— *Gemini: …*" after each APPEARED, an **Object descriptions (Gemini)** section (crop + lines per object ID; "pending (quota)"; how many described detections the cloud did not place), and **Ask the investigator** on high/critical alerts. The investigator runs only when clicked, is cached while the app runs, and protects the quota.<br>Reference runs are unchanged. |
| `src/cloud/derived.py` | Thumbnails can live in another folder (`thumbs_dir` meta): an uploaded run's are inside its package. |
| `src/agent/tools.py`, `qa_agent.py` | New tool `get_object_descriptions(object_id?, object_type?)`, 11 tools in all. The offline router answers "What did Gemini say about the objects?", which replaces the YOLO-accuracy suggestion for uploaded runs. |

**Decision:** the spec asks for a "description column in the event log". The event log is a list of brief-style lines, so the description is appended to each object's APPEARED line, and the full set is in the new section.

**Local check in the browser (`gate_demo`):**
- 176 frames, 42 edge rows → 2 objects, 4 events and 3 alerts, reasoned in 0.1 s
- all sections and crops shown, no errors
- **Visible limit:** `car-unknown-1` collects "black car" and "white car" descriptions, because cars whose colour could not be read share one unknown-colour ID (V2 known limit). Gemini's text makes this visible.

**Tests:**
- `test_run_cloud.py` (3, new): the same edge output through the upload package and `run_cloud` gives **identical** sightings, objects, events and alerts to `run_session`; the default origin and the meta are checked.
- `test_dashboard.py`: +2 for uploaded runs (fixture package with a stand-in YOLO and a fake Gemini: reasoned and shown, run details, descriptions in the event log and section, investigator button, chatbot answer), and controls are found by label.
- `test_agent_tools.py`: 11 tools, and the descriptions tool on a reference run.
- The cloud path imports and runs with cv2, torch, ultralytics and matplotlib blocked.

All tests pass.

## V3 Phase 6: README demo section, closing the V3 build (11 December 2026)

Phase 5 was committed and pushed as `43d47af`.

**Hosted check after Phase 5.** After Streamlit Cloud redeployed, the live app (<https://drone-security-agent-auair.streamlit.app>) showed **Runs → Uploaded runs → gate_demo**, reasoned **on Streamlit Cloud** in 0.1 s from 42 edge rows. The result was 2 objects, 4 events and 3 alerts, the same as locally, with all sections and thumbnails and no errors. So the full journey works: frames + telemetry → laptop (YOLO, Gemini) → automatic push → GitHub → Streamlit Cloud reasoning → dashboard.

**README:**
- New section **"Demo: frames + telemetry in, analysis out"**, first in the contents, with the journey diagram and the honest "batch, not live (2–4 minutes)" note.
- It is written for VS Code: activate the environment, then the three commands (export the test input, run the folder, open the dashboard link), with what you should see at each step, and how to retry Gemini (`--describe-only`) or the push (`--push-only`).
- A busier optional window (the roundabout) and the YOLO-vs-Gemini example from the real run.
- The known limits, the file map and the build history were updated, and the test count is now 229.

### V3 decisions made without asking (all recorded in the phases above)

1. **Camera pitch:** when `camera_pitch_deg` is missing, it is taken from the AU-AIR session in the file names, else the settings default. The source is shown in the console and the manifest.
2. **Flight start point:** an uploaded run's start point is its own first telemetry row, not the AU-AIR session's.
3. **Edge alarms:** `edge_alarms.jsonl` (the edge's offline backup alarms) is part of the run package, so EDGE_BACKUP alerts work for uploaded runs.
4. **Overwriting:** an existing run name is refused rather than overwritten (pushed runs are history).
5. **Gemini proof:** the numbered keyframes and crops are saved in the package. They prove what Gemini saw and let `--describe-only` work without the frames.
6. **Push order and guards:** commit the run path, then pull --rebase, then push. The push stops if other files are staged or other local commits are waiting.
7. **Event log:** the description is appended to each object's APPEARED line, since the event log is a list rather than a table.
8. **Camera size:** the camera image size comes from the run, so frames that are not 1920 × 1080 are placed correctly.

### Tests

There are **229 tests, all passing** (V2 ended at 184): 45 new or updated in V3, across 9 test files. None needs the GPU, real Gemini calls or the 2.3 GB dataset. The git test uses a temporary bare repository.

### AI usage

All V3 code, tests, runs, pushes and documents were written by Claude Code. It also checked the demo run in the browser, locally and on the hosted app.
