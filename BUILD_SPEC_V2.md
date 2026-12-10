# BUILD SPEC V2: Real data only (AU-AIR), data-log dashboard + chatbot

> **For Claude Code.** This file **replaces `BUILD_SPEC_ADDENDUM.md`** (delete that file) and changes the scope of `BUILD_SPEC.md`. Where they disagree, **this file wins**. All ground rules in Section 0 of `BUILD_SPEC.md` still apply, **except rule 1 (no git): the user now wants you to manage git and GitHub for this project, following Section 12 of this file exactly.**
>
> Read `BUILD_SPEC.md`, `docs/BUILD_LOG.md` and this file fully before you start. Work in the phases in Section 9. Stop after each phase, run the tests, and report.

---

## 1. What changed and why

The user's decisions:

1. **Real data only.** The simulated night scenario is no longer used, anywhere. Everything is built and tested on the **AU-AIR** real drone dataset already in `data/auair/`.
2. **Two-stage testing:**
   - **Stage A: annotated.** Use AU-AIR's **ground-truth boxes** as the detector output (a perfect detector). This tests everything *after* detection (telemetry → ground position → object ID → sightings → events → alerts → chatbot) without detector errors mixed in.
   - **Stage B: non-annotated.** Hide the annotations and run **YOLO-nano** on the raw frames, then run the identical downstream pipeline. Compare Stage B with Stage A to see how detector errors change the results.
3. **No invented geography.** AU-AIR shows **public roads**, one of the very few public drone datasets that has per-frame telemetry and labelled vehicles and people. The user does **not** want gates, parking areas or property zones drawn onto it. So there is **no IN/OUT and no zones**. Instead, movement is described with things that come straight from the data: moving **towards / away from** a fixed real reference point (the flight's start point), compass direction, speed, stopped vs moving, appeared in / left the camera view. See Section 4.4. Every place in the app and README must say plainly that the footage is of public roads and why it was used.
4. **Dashboard scope cut to two pages:** a **data-log dashboard** and a **chatbot**. Everything else (overview KPIs, map replay, "try your own frames", scale/design, "how it works", live video upload) is **removed**. The user covers design and scale in his report.

---

## 2. Clean-up first (Phase 0)

Delete everything that only existed for the simulation. **Before deleting, print the full list of paths you will delete and their total size, then delete.** Do not delete anything outside this list without asking.

**Delete (data):**
- `data/scenarios/`, `data/night_demo/`, `data/demo/`, `data/tmp/`, `data/cache/`
- `data/cloud.db`, `data/benchmark.json`, `data/edge_alarms.jsonl`

**Delete (code and tests that only serve the simulation or the removed tabs):**
- `src/sim/scenario.py`, `src/sim/render.py`
- `src/edge/text_parser.py` and `tests/test_text_parser.py`
- `scripts/generate_scenario.py`, `scripts/benchmark.py`
- Tests that depend on the night scenario: `test_events.py`, `test_rules.py`, `test_grouping.py`, `test_end_to_end.py`, `test_uploader.py`, `test_backup_rule.py`, `test_frame_index.py`, `test_agent_fallback.py`, `test_agent_tools.py`. They are **rewritten** against AU-AIR fixtures in Phase 6 (Section 8). Do not keep tests that silently skip.
- `BUILD_SPEC_ADDENDUM.md`
- `src/cloud/zones.py`, `tests/test_zones.py`, `config/property_map.json` (zones are no longer used; replaced by Section 4.4)

**Keep and reuse (move if noted):**
- `src/sim/camera.py`: still needed for pixel → ground maths. **Move it to `src/cloud/camera.py`**, update imports, delete the empty `src/sim/` folder.
- `src/edge/colour.py`, `src/edge/uploader.py`, `src/edge/backup_rule.py`, `src/edge/detector.py`, `src/edge/edge_runner.py` (adapt to the new frame source)
- All of `src/cloud/` and `src/agent/` (adapt as described below)
- `tests/test_camera.py`, `tests/test_georef.py`, `tests/test_colour.py`, `tests/test_formatting.py` (update any fixtures that used the old property map)
- `data/auair/*.zip` (the dataset; never delete, never commit)

Update `README.md` and `.gitignore` (add `data/auair/*.zip`, `data/runs/*/frames/` if large). Record the clean-up in `docs/BUILD_LOG.md` with the exact list deleted.

---

## 3. The dataset (verified facts; read the zips directly, never unzip the 2.3 GB archive)

- `data/auair/auair2019data.zip`: 32,824 JPEG frames under `images/`, 1920×1080, named `frame_<session>_x_<index>.jpg`.
- `data/auair/auair2019annotations.zip`: contains `annotations.json`.
- `categories` (index = class id): `["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]`.
- One item per frame in `annotations`, with these fields:
  - `image_name`
  - `image_width:` (**the key really ends with a colon**)
  - `image_height`
  - `platform` (Parrot Bebop 2)
  - `time`: `{year, month, day, hour, min, sec, ms}`. **`hour/min/sec` is the session start (the same for every frame in a session); `ms` is the offset from that start in milliseconds.** Frames are ~5 fps. Frame time = session start + ms/1000. Verify on a few frames first.
  - `latitude`, `longtitude` (**misspelled**)
  - `altitude` in **millimetres**
  - `linear_x/y/z` (velocity, m/s)
  - `angle_phi/theta/psi` (drone roll/pitch/yaw in **radians**; yaw = heading)
  - `bbox`: list of `{top, left, height, width, class}`
- **Camera gimbal pitch is not recorded.** The paper says 45°–90°. Make it a per-session setting and **calibrate it** (Section 4.3).
- Some sessions repeat frame indices. Drop duplicates.
- Sessions (frames, altitude range):

| Session | Frames | Alt (m) | Note |
|---|---|---|---|
| 20190829091111 | 2,592 | 12.7–29.4 | many humans + cars, **primary demo session** |
| 20190905091750 | 5,734 | 3.3–12.7 | |
| 20190905103112 | 6,840 | 14.5–20.7 | |
| 20190905111947 | 771 | 8.4–30.5 | |
| 20190905112522 | 5,358 | 10.9–30.3 | |
| 20190905142119 | 2,962 | 10.0–30.6 | humans + bicycles, **secondary session** |
| 20190905143505 | 1,580 | 2.8–29.7 | gappy indices |
| 20190906150731 | 6,986 | 4.0–30.5 | |

- Licence: Creative Commons **Attribution-NonCommercial(-ShareAlike)** (from the file). Credit it in the README and the dashboard footer: *Bozcan & Kayacan, "AU-AIR: A Multi-modal UAV Dataset for Low Altitude Traffic Surveillance", ICRA 2020.*

---

## 4. Data pipeline on AU-AIR

### 4.1 Frame source (`src/edge/auair_source.py`)

`iter_frames(session, start_index=None, end_index=None, with_annotations=True)` yields, in time order:

```python
class AuairFrame(BaseModel):
    session: str
    frame_index: int
    time: datetime              # session start + ms
    image_name: str
    telemetry: Telemetry        # lat, lon, altitude_m, heading_deg (from psi), pitch_deg (setting), roll/pitch of drone body
    gt_boxes: list[GtBox] | None   # None when with_annotations=False (Stage B)
```

Images are read lazily from the zip (`zipfile` + `cv2.imdecode`), only when needed (colour reading, YOLO, thumbnails).

### 4.2 Edge for each stage

The edge still **only senses** and produces `UploadRow`s, exactly as in `BUILD_SPEC.md` 7.4 (type, colour, confidence, drone GPS, altitude, heading, pitch, box).

- **Class mapping** (AU-AIR and YOLO/COCO → our types): Human/person → `person`; Car → `car`; Van → `van`; Truck/Trailer → `truck`; Bus → `bus`; Motorbike/Bicycle → `bike`. A trailer behind a truck: drop trailer boxes that overlap a truck box (IoU > 0.3) so one vehicle isn't logged twice.
- **Stage A detector:** `GroundTruthDetector`. Returns the AU-AIR boxes, `confidence = 1.0`.
- **Stage B detector:** `YoloDetector`. Runs the pre-trained nano model of the current Ultralytics YOLO release **locally on the user's GPU** (RTX 3050, 4 GB VRAM). Check the current Ultralytics docs for the model name. Batch size small enough for 4 GB VRAM; fall back to CPU if CUDA is unavailable, and say so. Confidence threshold 0.30, NMS IoU 0.5. It must **not** read annotations at all.
  - Install `torch` (CUDA build) + `ultralytics` into the local virtual environment only (`requirements-local.txt`). Do **not** add them to `requirements.txt`: the deployed dashboard never runs YOLO, it only reads precomputed results.
- **Colour** (both stages): crop each box from the frame, apply the existing white-balance + HSV bucket logic (`colour.classify_colour_from_image`), using a road-surface reference patch (median of the frame's lower band, or a per-session patch in config). Persons: upper half of the box (clothing). Below confidence threshold → `unknown`. Very small boxes (< 20 px on the short side) → `unknown`.
- **Processing rate:** default every frame (~5 fps, matching the spec's 5 fps edge rate). Configurable `edge.frame_step`.

### 4.3 Ground positions and camera-pitch calibration (`scripts/calibrate_pitch.py`)

The cloud converts each row to a ground position with the existing `camera.pixel_to_ground` + telemetry (bottom-centre of the box).

AU-AIR has no gimbal pitch, so calibrate it per session: in Stage A, take objects that are clearly **parked** (boxes that stay near-identical in the image for ≥ 10 s while the drone hovers, or tracks that the grouping marks as stationary). For candidate pitches 45°–90° in 5° steps, compute how much each parked object's ground position **spreads** as the drone moves and turns. Pick the pitch with the smallest median spread. Also tune the image field of view (Bebop 2: wide; try 70°–100°) if it clearly helps. Save the choice per session in `config/auair_sessions.yaml`, record the numbers in BUILD_LOG, and keep the spread plot (`data/runs/<session>/calibration.png`). This is real evidence that telemetry-based positioning works, and the user will cite it in his report.

### 4.4 Movement description without zones (`src/cloud/motion.py`)

**Do not create zones, gates, parking areas or any property layout.** All movement descriptors must be computed from real data only.

**Reference point = the flight's start point:** the GPS position of the session's first frame (stored in `config/auair_sessions.yaml` as `reference_point`, labelled "flight start point" everywhere; it stands in for where a docked drone would be based). Every ground position is in local metres relative to it.

For each object (from its sightings, smoothed over a short window, e.g. a 2 s moving median, to remove jitter):
- **distance_to_reference_m** and its trend.
- **Direction of travel**: compass bearing of movement, shown as one of 8 directions (N, NE, E, ...), only when the object is moving.
- **Speed** (m/s, and km/h for display).
- **Moving / stopped**: stopped if it moves less than `stop_radius_m` (default 2 m) over `stop_min_s` (default 10 s).

Derived **events** (replace IN / OUT / PARKED / LOITER; same `Event` model, with `type` changed and a `details` dict):

| Event | Rule (all thresholds in `settings.yaml`) | Brief-style log line |
|---|---|---|
| `APPEARED` | first sighting of an object ID in a viewing stretch (after it was not seen for ≥ `max_obs_gap_s`) | "White car appeared, 09:14:05, 42 m from the start point." |
| `LEFT_VIEW` | last sighting before a gap ≥ `max_obs_gap_s` or the session end | "White car left the camera view, 09:15:20." |
| `APPROACHING` | distance to the reference point decreases by ≥ `trend_min_m` (default 5 m) over ≥ `trend_min_s` (default 3 s); emitted once when the trend starts | "White car coming towards the start point, heading NE at 28 km/h, 09:14:10." |
| `MOVING_AWAY` | the same, with distance increasing | "Truck moving away from the start point, heading SW at 35 km/h, 09:16:02." |
| `STOPPED` | moving → stopped (per the rule above); `duration_s` filled when it moves again or leaves view | "Van stopped for 2 min 10 s, 09:18:00." |
| `LOITER` | a **person** stopped for ≥ `loiter_min_s` (default 60 s) | "Person loitering, 09:21 (3 min, 18 m from the start point)." |

Keep observed vs inferred: if a trend or stop spans a gap in observation, mark it `inferred=True` with the window, as before.

**Alert rules** (replace the zone-based rules; no zones, no gate):

| rule_id | Condition | Severity |
|---|---|---|
| `PERSON_LOITER` | LOITER event | high inside the demo after-hours window, otherwise medium |
| `VEHICLE_STOPPED_LONG` | vehicle STOPPED ≥ `vehicle_stop_alert_s` (default 120 s) | medium |
| `CLOSE_APPROACH` | any object comes within `protected_radius_m` (default 15 m, configurable) of the reference point | high for persons, medium for vehicles. Label it "within N m of the flight start point (stand-in for the drone's dock)" |
| `REPEAT_APPEARANCE` | the same object ID APPEARS again after leaving view for ≥ `repeat_gap_s` (default 60 s) | low ("White car seen again, 2nd time today") |
| `AFTER_HOURS_ACTIVITY` | any APPEARED event inside the configured demo after-hours window | medium, labelled "demo after-hours window" |
| `UNWATCHED_GAP` | a gap in observation (missing frames or camera turned away) ≥ `gap_alert_s` | info |

Cooldown and deduplication as before. Every `reason` contains the numbers (distance, speed, duration, times).

The dashboard and README must state: **"Real drone footage of public roads (AU-AIR). It was chosen because it is one of the very few public drone datasets with per-frame telemetry and labelled vehicles and people. No property layout is assumed; movement is described relative to the flight start point."**

### 4.5 Cloud pipeline: unchanged logic, new inputs

Reuse `src/cloud/` as is (grouping by type + colour + plausible distance, sightings, coverage, events with hysteresis and inferred windows, rules, frame index, formatting). Adapt only:
- **Per-run databases:** `data/runs/<session>/<stage>/cloud.db` where `<stage>` ∈ `A_annotated`, `B_yolo`. Same schema as `BUILD_SPEC.md` 8.1 (`sightings`, `coverage`, `alerts`, `meta`).
- **Time:** keep the **real timestamps** (daytime in August/September 2019). Do **not** shift times. Make the after-hours window configurable in `settings.yaml` (e.g. `after_hours: {start: "09:30", end: "10:00"}`), labelled everywhere as "demo after-hours window". Rules that don't depend on time (loitering, stopped, close approach, repeat appearance) run normally.
- **Coverage:** no zones. Store the camera **ground footprint** per interval instead: change the `coverage` table column `zones_covered` to `footprint_wkt` (polygon in local metres, merged across consecutive frames while the drone barely moves) plus `centre_x_m, centre_y_m`. Coverage answers "was this spot being watched at time t?" and gaps between frames (missing indices) are real gaps.
- **Grouping thresholds:** re-check speed/distance thresholds against real data (5 fps, real speeds) and note any change in BUILD_LOG.

### 4.6 Runner (`scripts/run_auair.py`)

```
python scripts/run_auair.py --session 20190829091111 --stage A   # ground-truth boxes
python scripts/run_auair.py --session 20190829091111 --stage B   # YOLO on raw frames
python scripts/run_auair.py --session 20190829091111 --compare   # Stage B vs Stage A report
```

Each run prints: frames processed, detections, rows uploaded, objects (IDs), events by type, alerts by rule, and processing speed. It also writes a few **thumbnails** (320 px wide JPEG with boxes and object IDs drawn) for frames that have events or alerts, plus one frame per 5 s, to `data/runs/<session>/<stage>/thumbs/`. Keep the total under ~15 MB per run, so runs can be deployed.

---

## 5. Evaluation (Stage A vs Stage B), `scripts/run_auair.py --compare`

Write `data/runs/<session>/comparison.json` and a readable `comparison.md`:

1. **Detector accuracy (YOLO vs ground truth), per frame:** precision and recall at IoU ≥ 0.5, overall and per type (person, car, van, truck, bus, bike). Also by altitude band (< 10 m, 10–20 m, > 20 m), since height matters from the air.
2. **Downstream agreement:** number of object IDs, events by type, and alerts by rule in A vs B. Match objects between A and B by type + colour + overlapping time + nearby positions, and report how many A objects B found, missed, or split into several IDs.
3. **Colour stability:** for each Stage A object, the share of its detections with the same colour bucket (it shows how reliable "type + colour" is as an ID on real footage).
4. **Ground-position quality:** the parked-object spread from 4.3, for the chosen pitch.

Report numbers honestly. Low YOLO recall from the air is expected for a COCO-trained model. Write one plain sentence of interpretation under each metric (e.g. "YOLO misses most people above 20 m"). **Do not fine-tune** YOLO unless the user asks.

---

## 6. Dashboard: two pages only (`src/app/streamlit_app.py`, rewrite)

Remove all other tabs and their code. Keep the app light (no torch/ultralytics import); it reads the run databases and thumbnails only.

**Sidebar (both pages):** session selector, stage selector (**A: annotated boxes** / **B: YOLO detections**), a short dataset credit, and the public-roads note from Section 4.4.

### Page 1: Data log

Filters at the top: time range (slider over the session's real times), object type, colour, event type, moving/stopped.

Sections, top to bottom:
1. **Counts row:** frames processed, objects logged, events, alerts (small, one line, no big KPI cards).
2. **Event log** (brief style, newest first): *"White car coming towards the start point, heading NE at 28 km/h, 09:14:10."* / *"Person loitering, 09:21 (3 min, 18 m from the start point)."*. Inferred events are marked "(not observed directly)".
3. **Alerts:** time, severity, message, reason, plus the investigator's recommendation in an expander.
4. **Sightings log (raw stored data):** the `sightings` table as stored (object_id, time, x_m, y_m), plus computed columns shown in a different colour and labelled "calculated, not stored": type, colour, distance to start point, speed, direction, moving/stopped.
5. **Frame lookup (frame index):** pick a time or an object → shows the matching frames list (time, objects, distance to start point, description) and the thumbnail with boxes and IDs where available. Include a one-click query "show all truck events" (and person/car).
6. **Download** buttons: CSV of the event log, alerts and sightings for the current filters.

### Page 2: Chatbot

- The existing Q&A agent (Gemini tool-calling loop + offline fallback router), pointed at the **selected session + stage database**.
- Suggested questions, updated for this data:
  - "What objects were seen in this flight?"
  - "Show all truck events"
  - "How many times was the white car seen?"
  - "What happened between 09:12 and 09:15?"
  - "Any alerts? Why?"
  - "Which person stood still the longest?"
  - "Which vehicles came towards the start point after 09:15?"
- Under each answer: an expander **"How the agent got this"** with the tool trace.
- A mode badge: "AI agent" or "offline mode".
- The agent's system prompt must mention: this is real footage of public roads, there are no zones or property boundaries (movement is relative to the flight start point), and which stage (annotated boxes or YOLO) the data comes from.

---

## 7. Agents

- **Q&A agent:** keep as built (tools, loop, cache, rate limit, fallback). Update tool descriptions and the fallback router's patterns for the new data (real times, the new event types, distances and directions; remove zone tools). Add a `compare_stages()` tool that returns the Section 5 summary, so the user can ask "how accurate was YOLO compared with the annotations?"
- **Alert investigator:** keep, unchanged logic, for high/critical alerts only, precomputed in `run_auair.py`.
- **Summary:** keep the one-sentence summary per run (shown at the top of Page 1 in small text), cached.
- No real Gemini calls in tests (mock `llm.py`).

---

## 8. Tests (rewrite against AU-AIR; small fixtures, never the 2.3 GB zip)

Create `tests/fixtures/auair_mini/`: a tiny annotations JSON (≈ 60–150 frames copied from the real file for one short stretch of the primary session, same field names and typos) + the matching JPEGs resized to 640 px (keep the fixture under ~5 MB). Tests:

| Test | Checks |
|---|---|
| `test_auair_source.py` | key typos read correctly; altitude mm→m; yaw rad→deg; time = start + ms; duplicates dropped; `with_annotations=False` returns no boxes |
| `test_class_mapping.py` | AU-AIR and COCO classes map to our types; trailer-on-truck dedup |
| `test_grouping.py` | on the fixture, a car visible across consecutive frames keeps one ID; two same-type-same-colour objects in one frame get different IDs |
| `test_motion.py` / `test_events.py` | on hand-built sightings: a straight path towards the reference gives one APPROACHING (not repeated every frame); jitter of ±1 m does not create events; standing still 70 s as a person gives STOPPED + LOITER; a gap > `max_obs_gap_s` gives LEFT_VIEW then APPEARED; bearings map to the right compass direction; speed is correct |
| `test_rules.py` | PERSON_LOITER, VEHICLE_STOPPED_LONG, CLOSE_APPROACH, REPEAT_APPEARANCE, AFTER_HOURS_ACTIVITY, UNWATCHED_GAP fire on hand-built events and not otherwise; cooldown works |
| `test_pipeline_stage_a.py` | full Stage A run on the fixture completes, writes sightings/coverage/alerts, and the demo DB paths are untouched |
| `test_detector_eval.py` | IoU, precision and recall correct on hand-made boxes |
| `test_compare.py` | A-vs-B object matching on hand-made inputs |
| `test_calibration.py` | on synthetic data generated with a known pitch, calibration recovers it within 5° |
| `test_agent_tools.py` / `test_agent_fallback.py` | rewritten for the fixture DB: tools return valid JSON with `total_count`; the six suggested questions answer correctly in offline mode |
| kept: `test_camera`, `test_georef`, `test_colour`, `test_formatting` | updated fixtures only |

Stage B (YOLO) is **not** run in the test suite (it needs the GPU and model weights). Mock the detector there and test only the wiring.

---

## 9. Phases

| Phase | Do | Done when |
|---|---|---|
| 0 | Git/GitHub setup + snapshot commit (Section 12.1), then clean-up (Section 2) | Repository created and pushed; snapshot commit exists; deletion list printed and executed; remaining tests pass or are listed for rewrite |
| 1 | AU-AIR source, class mapping, Stage A edge (GT detector + colour), fixtures | source/mapping tests pass |
| 2 | Calibrate pitch (4.3) for the primary + secondary sessions; set the reference point; build `motion.py` and the new events/rules (4.4) | `calibration.png`, `auair_sessions.yaml` exist; a plot of object tracks relative to the start point (`tracks.png`) saved for review; numbers in BUILD_LOG |
| 3 | Stage A full run on both sessions | DBs + thumbnails written; the run report shows objects, events and alerts; **stop and show the user the event log and alert list for review before going on** |
| 4 | Stage B: YOLO on GPU, same pipeline | DBs + thumbnails written; speed reported (frames/s on GPU) |
| 5 | Comparison (Section 5) | `comparison.md` written with plain-language interpretation |
| 6 | Tests rewritten (Section 8) | full `pytest` green |
| 7 | Dashboard (2 pages) + agents updated | app runs locally; both pages work for both sessions and both stages; offline chatbot answers the six questions |
| 8 | README + BUILD_LOG | a non-developer can reproduce Stage A, Stage B, compare, and run the dashboard |

**Update `docs/BUILD_LOG.md` at the end of every phase** (not all at the end), with deviations and which parts were AI-generated.

---

## 10. Deployment (Streamlit Community Cloud)

The deployed app ships only: the code, `data/runs/**/cloud.db`, thumbnails, comparison files, configs and the AI cache. **Never the AU-AIR zips.** Keep the repository under ~100 MB and every file under 50 MB. `requirements.txt` stays light (no torch/ultralytics/opencv needed by the dashboard; if thumbnails are pre-rendered JPEGs, Pillow is enough).

The **one-time** Streamlit Cloud setup is done by the user in the browser (Section 12.5). After that, every push to `main` redeploys the app automatically.

## 11. Acceptance checklist

- [ ] No simulated data or simulation code remains; the deletion list is in BUILD_LOG.
- [ ] No zones, gates or property layout anywhere; movement is described relative to the flight start point; the public-roads note appears in the dashboard and README.
- [ ] Stage A and Stage B runs exist for the primary and secondary sessions.
- [ ] `comparison.md` reports YOLO precision/recall (overall, per type, per altitude band), downstream agreement, colour stability and position spread, each with a plain-English line.
- [ ] The dashboard has exactly two pages (Data log, Chatbot), a session and stage selector, real timestamps, brief-style logs and alerts, a frame lookup with thumbnails, and CSV downloads.
- [ ] The chatbot answers the six suggested questions offline and shows its tool trace; with a Gemini key it uses the AI agent.
- [ ] `pytest` passes; no test touches the 2.3 GB zip.
- [ ] Git and GitHub handled per Section 12: one commit per finished phase, pushed; no secrets, no zips, no `.venv` in the repository; the repository is under 100 MB; AU-AIR credited.

---

## 12. Git and GitHub: you manage it (new rule, replaces `BUILD_SPEC.md` Section 0 rule 1)

The user wants no git complexity. You handle version control end to end, safely.

### 12.1 One-time setup (Phase 0, before the clean-up)

1. Check that `git` and the GitHub CLI `gh` are installed (`git --version`, `gh --version`). If either is missing, tell the user exactly what to install (with the official download page) and stop.
2. Check the login with `gh auth status`. **If not logged in, do not try to log in for the user and never handle passwords or tokens.** Ask the user to run `gh auth login` himself (browser sign-in), then continue.
3. Set the git identity for this repository only if it isn't set (`git config user.name` / `user.email`). Ask the user for the values; don't guess.
4. If the folder is not yet a git repository: `git init -b main`.
5. **Ask the user once** for the repository name (suggest `drone-security-agent`) and visibility (suggest **public**: Streamlit Community Cloud deploys public repos most simply, and FlytBase reviews the app, not the code). Then create it with `gh repo create <name> --<visibility> --source . --remote origin`. Do not create a repository without this confirmation.
6. Before the first commit, make sure `.gitignore` contains at least: `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `.streamlit/secrets.toml`, `data/auair/`, `data/runs/**/frames/`, `*.pt`, `*.onnx` (model weights are downloaded, not committed), `.claude/`, OS junk (`Thumbs.db`, `.DS_Store`).
7. **Commit the current state first** (before deleting anything in Phase 0) with the message `chore: snapshot before switching to AU-AIR real data`, and push. This keeps the old simulated build recoverable from git history, so the Phase 0 deletions are safe.

### 12.2 Every phase

At the end of each phase, **only after its tests pass**:

1. `git status` → review what changed.
2. **Safety check before staging** (stop and tell the user if any check fails):
   - no file larger than 50 MB;
   - nothing under `data/auair/`, no `.venv/`, no model weights;
   - no secrets: search the staged files for `AIza` (Google API keys), `GEMINI_API_KEY =` with a value, `api_key=`, `token`, `password`. `secrets.toml.example` with a placeholder is fine.
3. Stage with explicit paths or `git add -A` only after the checks pass.
4. Commit with a clear message: `phase <n>: <what was built>` (e.g. `phase 3: stage A runs on AU-AIR sessions 20190829091111 and 20190905142119`). Add the BUILD_LOG update in the same commit.
5. `git push origin main`.
6. Write the commit hash in `docs/BUILD_LOG.md` under that phase (in the next commit).

### 12.3 Never

- Never `git push --force`, `git reset --hard` on pushed commits, rebase pushed history, or delete branches or the remote repository.
- Never commit secrets, the AU-AIR zips, `.venv`, or model weights.
- Never change repository visibility, collaborators or settings after creation without asking.
- If a push is rejected (e.g. someone changed the remote), stop and explain it to the user in plain words; don't force anything.

### 12.4 Pushing run results

Run outputs that the dashboard needs (`data/runs/**/cloud.db`, thumbnails, `comparison.json/.md`, calibration plots) **are** committed, so the hosted dashboard shows the latest runs. After each successful `run_auair.py` run in a phase, check the total size (`data/runs/` must stay under ~60 MB) before committing.

### 12.5 Streamlit Cloud: one-time user steps (write these in the README)

Put a short, numbered section in the README for the user:
1. Go to share.streamlit.io and sign in with GitHub.
2. "Create app" → pick the repository, branch `main`, main file `src/app/streamlit_app.py`, Python 3.11.
3. In "Advanced settings → Secrets", paste `GEMINI_API_KEY = "<your key>"`.
4. Deploy. From then on, every push Claude Code makes updates the live app automatically (about 1–2 minutes).

Also add a short README section **"How updates reach the live app"**: run on the laptop → Claude Code commits and pushes → Streamlit redeploys.
