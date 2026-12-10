# BUILD SPEC V3: "Frames + telemetry in, analysis out" demo journey

> **For Claude Code.** Builds on the finished V2 project. Read `BUILD_SPEC_V2.md` (still valid, including Section 12 on git), `docs/BUILD_LOG.md` and this file before starting. Where they disagree, **this file wins**. Do not break existing runs, pages or tests.

## 1. Goal

The user must be able to **demonstrate on camera** that the system takes **a folder of frames + a telemetry file** as input, and that the hosted dashboard then shows the analysis. The journey:

```
 LAPTOP (edge)                                         GITHUB          STREAMLIT CLOUD (cloud)
 frames/ + telemetry.csv
   -> YOLO (GPU) + colour  -> raw facts (edge rows)
   -> Gemini: short description of detected objects
   -> automatic git commit + push of this run only  --> repository --> app picks up the new run
                                                                       -> runs the cloud reasoning
                                                                          (IDs, movement, events, alerts)
                                                                       -> Data log + Chatbot show it
```

It is a **batch** journey (results appear on the hosted app a few minutes after the run finishes), not live streaming. Say so honestly in the README and the dashboard.

## 2. Input format (what the user hands to the system)

```
<run_folder>/
├── frames/          JPEG frames (any file names; sorted by the telemetry file's order)
└── telemetry.csv    one row per frame
```

`telemetry.csv` columns (header required):

| column | required | meaning |
|---|---|---|
| `image_name` | yes | file name in `frames/` |
| `time` | yes | ISO timestamp, e.g. `2019-08-29T09:17:45.4` |
| `lat`, `lon` | yes | drone GPS (degrees) |
| `altitude_m` | yes | metres above take-off |
| `heading_deg` | yes | 0–360, clockwise from north |
| `camera_pitch_deg` | no | if missing, use the calibrated value for the AU-AIR session (from `config/auair_sessions.yaml`) or the settings default |

Validation before any processing (clear, plain-English errors; never silently continue):
- every frame has a row and every row has a frame; list mismatches (missing rows for under 1 s of frames may be interpolated, with a warning; more → error);
- times strictly increase; lat/lon in range; altitude plausible (0–500 m; if it looks like millimetres, stop and say so);
- print a summary before YOLO starts: frames, duration, frame rate, altitude range, heading range, start/end time.

## 3. Script 1: make a test input from AU-AIR (`scripts/export_test_input.py`)

```
python scripts/export_test_input.py --session 20190829091111 --start 1900 --seconds 60 --out test_inputs/gate_demo
```

- Copies the frames of that window from the AU-AIR image zip into `<out>/frames/` (original file names).
- Writes `<out>/telemetry.csv` from `annotations.json`, using **only** time, latitude, `longtitude`, altitude (mm → m), `angle_psi` (rad → heading degrees). **No boxes or classes are written anywhere in the output.**
- `--list` prints sessions and good windows (reuse the existing session table logic).
- `test_inputs/` is git-ignored (frames are large; only results are pushed).

## 4. Script 2: run the edge on a folder (`scripts/run_folder.py`)

```
python scripts/run_folder.py --frames test_inputs/gate_demo/frames --telemetry test_inputs/gate_demo/telemetry.csv --name gate_demo
```

Options: `--name` (run name, default = folder name + timestamp), `--max-frames N`, `--no-push`, `--no-describe`, `--describe-only <run_name>` (retry Gemini later, then push).

What it does, in order, with **clear console output designed to be filmed** (a step header per stage, a progress bar, one summary line per stage, a final box with the results and the dashboard link):

1. **Read and validate input** (Section 2). Print the summary.
2. **Edge sensing**: for each frame, YOLO (the existing Stage B detector, GPU, CPU fallback) + colour reading → `UploadRow`s, using the given telemetry. Reuse `run_edge` and the existing detector/colour code; add a `FolderSource` frame source next to the AU-AIR one. **This path must never open AU-AIR annotations.**
3. **Gemini descriptions** (Section 5).
4. **Write the run package** to `data/uploads/<name>/`:
   - `manifest.json`: name, created time, input frame count, duration, detector model, device (GPU name/CPU), edge speed (frames/s), telemetry source file name, Gemini model used and calls made, app version (git commit hash).
   - `edge_rows.csv.gz`: raw facts only (row_id, frame_no, time, object_type, colour, confidence, box). **No object IDs**: IDs are a cloud decision.
   - `telemetry.csv`: the validated, normalised copy.
   - `descriptions.json` (Section 5).
   - `thumbs/`: frames with YOLO boxes drawn (no IDs), for frames with detections (cap ~120 thumbnails, 320 px JPEG), plus `crops/` used for descriptions (cap as in Section 5). Keep the whole package **under 10 MB**.
5. **Push automatically** (Section 6), then print: "Pushed as <commit>. The dashboard will show run '<name>' in about 2–4 minutes: <app URL>".

## 5. Gemini descriptions on the laptop

The user wants "YOLO identifies, Gemini briefly elaborates". Gemini runs **once, at upload time, on the laptop** (this avoids re-asking Gemini every time the hosted app restarts, because the free quota is only ~20 requests/day per model).

- Pick up to `describe.max_calls` (default **8**) **keyframes**: frames where new detections appear (compared with the previous second), spread across the run.
- One Gemini call per keyframe: send the frame (resized to 768 px) with the detections numbered on it, and ask for **one short factual line per numbered detection** (vehicle type/colour/what it is doing; person clothing/action), no guessing of identities, JSON output.
- Save to `descriptions.json` as a list of `{row_id, frame_no, time, text, model}`, keyed by **row_id** (not object ID). The cloud maps row_id → object ID later, so each object gets the descriptions of its own detections.
- Use the existing `llm.py` (key from `.streamlit/secrets.toml`, model fallback list, cache, rate limits). If there is no key or the quota runs out: write what you have, mark the rest `"pending"`, still push, and print how to retry with `--describe-only`.

## 6. Automatic push (no Claude Code involved) (`src/tools/git_push.py`)

Called by `run_folder.py` at the end (skip with `--no-push`). It must be safe to run by the user alone:

1. Check `git` is available, the folder is the project repository, the branch is `main`, and a remote `origin` exists. If not, print plain-English instructions and stop (the run package stays on disk).
2. Stage **only** `data/uploads/<name>/` (explicit path). Never `git add -A`.
3. Safety checks on the staged files: total < 10 MB, no file > 5 MB, no secrets (`AIza`, `api_key`, `GEMINI_API_KEY` with a value, `password`, `token`). Any failure → unstage, explain, stop.
4. `git pull --rebase --autostash origin main` (in case the remote moved), then commit `run: <name> (<frames> frames, <duration> s)` and `git push origin main`.
5. Never force-push, never touch other files, never change git settings. On any error: print what happened in plain words and how to fix it; the run stays on disk; the user can re-run with `--push-only <name>`.

## 7. Streamlit: cloud reasoning on uploaded runs

- **Run selector** (sidebar): two groups: "AU-AIR reference runs (Stage A / Stage B)" (existing) and **"Uploaded runs"** (every folder in `data/uploads/` with a `manifest.json`, newest first). A "Check for new runs" button clears the cache.
- For an uploaded run, the app runs the **cloud pipeline itself** from `edge_rows.csv.gz` + `telemetry.csv`: georeferencing, grouping into object IDs, coverage, movement, events, rules, alerts, into a temporary SQLite database. Split the existing `run_session` so this cloud part is a function `run_cloud(edge_rows, telemetry, settings) -> CloudDB` used by both paths (no duplicated logic). Cache with `st.cache_resource` keyed by the manifest's hash. Show a small note: "Reasoned on Streamlit Cloud in 0.4 s from 1,240 edge rows."
- **Descriptions** appear in the Data log: a new "Object descriptions (Gemini)" section listing each object ID with its descriptions and the crop image, and a "description" column in the event log where available. Pending descriptions show "pending (quota)".
- The **Chatbot** works on uploaded runs too, with a new tool `get_object_descriptions(object_id?)`.
- The run's `manifest.json` is shown in a small "Run details" expander (input files, frames, telemetry, detector, device, speed, Gemini calls), so the demo proves where the input came from.
- Investigator recommendations for high/critical alerts: run on Streamlit only when the user clicks "Ask the investigator" (to protect the quota), cached while the app runs.

## 8. Tests

- `test_telemetry_csv.py`: valid file passes; missing rows, non-increasing time, millimetre altitudes and bad GPS each give the right error; short gaps are interpolated.
- `test_folder_source.py`: frames are matched by name and order; **AU-AIR annotations are never opened** (patch `open`/`zipfile` to fail on `annotations`).
- `test_export_test_input.py`: on the fixture, the output has frames + a telemetry CSV and **no box/class data anywhere**.
- `test_run_cloud.py`: `run_cloud` on fixture edge rows gives the same objects/events as the existing Stage pipeline on the same input.
- `test_descriptions.py`: keyframe selection, cap respected, pending entries when the (mocked) LLM fails, row_id → object mapping.
- `test_git_push.py`: run against a temporary local bare repository: only the run folder is committed; secret and size checks block the push; no force-push.
- All existing tests still pass.

## 9. README: "Demo: frames + telemetry in, analysis out"

A short numbered section with the exact three commands (export test input, run folder, open the dashboard link), what the user should see at each step, the 2–4 minute wait, and how to retry Gemini or the push.

## 10. Phases

| Phase | Do | Done when |
|---|---|---|
| 1 | Telemetry CSV format + validation, `FolderSource`, `export_test_input.py` | tests pass; a 60 s test input exported from session 20190829091111 |
| 2 | `run_folder.py` edge + package + filmed-style console output | run completes on the test input; package < 10 MB |
| 3 | Gemini descriptions on the laptop | descriptions.json written (or pending without a key) |
| 4 | `git_push.py` + `--push-only` | test against a temporary repo passes; a real push of the test run works |
| 5 | Streamlit: `run_cloud` split, uploaded-run selector, descriptions, run details, chatbot tool | the pushed run appears on the hosted app and reasons correctly |
| 6 | README demo section, BUILD_LOG | the user can do the whole demo from the README alone |

Commit and push at the end of each phase as in V2 Section 12.
