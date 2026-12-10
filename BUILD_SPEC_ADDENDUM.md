# BUILD SPEC ADDENDUM: Real video upload + "How it works" view

> **For Claude Code.** The base build (`BUILD_SPEC.md`, Phases 1–8) is complete and all tests pass. This addendum adds two things the user needs. Read `BUILD_SPEC.md`, `docs/BUILD_LOG.md` and this file before starting. **All ground rules in Section 0 of `BUILD_SPEC.md` still apply: no git commits, no pushes, no GitHub actions.** Do not break any existing test.

## Why this addendum exists

1. The user expected to **upload real drone footage** and watch the agent process it live. The base build only runs on a simulated scenario and typed frames.
2. The dashboard does not show **the design work behind the system**: the edge/cloud split, the information flow, the minimal database, and the decisions that led there. Reviewers never read the code, so the app itself must explain the design.

Priority order: **Phase 10 first** (it's quick and shows the design work), then **Phase 9**. If time runs short, a working Phase 10 matters more than a half-working Phase 9.

---

## Phase 9: "Upload drone video" tab (real video, processed live)

### 9.1 What the user sees

A new tab, **Upload drone video**, placed second (after "How it works", see Phase 10):

1. Upload a video (`mp4`, `mov`, `avi`; max 100 MB; max 90 seconds processed. Longer clips are trimmed with a visible note).
2. Optional: upload a telemetry CSV (format in 9.5). Without it, the app uses **fixed-camera mode** (9.4).
3. Set zones (9.4), then press **Start**.
4. The video is processed **frame by frame with live updates**, like a live feed:
   - left: the current frame with boxes, object IDs and the zone overlay drawn on it;
   - right, updating live: the **edge upload rows** as they are produced, the **sightings** table growing, and an **alert feed** where new alerts appear the moment a rule fires;
   - a progress bar and a "processing speed" readout (frames/s) so the reviewer can see it keeps up with real time.
5. When finished: a results panel with the event log (brief style), all alerts, the frame index for this video, a **one-sentence AI summary of the video** (brief brownie point B9), and the Q&A agent working on **this video's data**.

Label it honestly in the UI: "Live processing of an uploaded clip (simulates a live drone stream)."

### 9.2 Detector: YOLO-nano via ONNX Runtime (light enough for Streamlit Cloud)

- **Do not add `torch` or `ultralytics` to `requirements.txt`.** They are too heavy for Streamlit Community Cloud.
- One-time export step, run **locally** by the user with `requirements-video.txt` installed: export the pre-trained nano model of the current Ultralytics YOLO release to ONNX at 640 px (e.g. `yolo export model=<nano>.pt format=onnx imgsz=640`). Write `scripts/export_onnx.py` that does this and saves `models/yolo_nano.onnx`. Check the current Ultralytics docs for the right model name and export syntax.
- The `.onnx` file (about 10–12 MB) is shipped in the repo so the deployed app can load it. Add `models/` to the project; do not gitignore the model file.
- Runtime: `onnxruntime` (CPU) + `opencv-python-headless` + `numpy` for pre/post-processing (letterbox resize, confidence threshold 0.35, NMS IoU 0.5). Add `onnxruntime` and `opencv-python-headless` to `requirements.txt` and confirm the total install stays well within Streamlit Cloud limits. If `opencv-python-headless` causes problems on Streamlit Cloud, use Pillow + numpy for decoding fallbacks and document it.
- Keep only COCO classes we use: person, bicycle, car, motorcycle, bus, truck. Map them to our types: `person`, `bike` (bicycle, motorcycle), `car`, `bus`, `truck`.
- Wrap it in `src/edge/yolo_onnx.py` with the same `detect(...) -> list[Detection]` interface as the existing detector, so the rest of the edge code is unchanged.
- Note in the UI and README: the model is pre-trained on ground-level photos (COCO); accuracy from high altitude is lower; production would fine-tune on aerial data such as VisDrone.

### 9.3 Edge processing for real video (reuse what exists)

- **Sampling:** process `video_fps` frames per second of video (default 2, configurable in `settings.yaml` under `video:`). Show the chosen rate in the UI.
- For each processed frame: YOLO → for each detection, crop the box and run the existing `colour.classify_colour_from_image(crop, reference)` with the white-balance step (reference patch: the user-selected road patch, or the whole-frame grey-world average if none is set) → `finalise_colour` (unknown below threshold) → build an `UploadRow` exactly like the simulated pipeline.
- Run the existing **edge backup rule** on each row.
- Push rows through the existing **uploader** and **cloud pipeline** (grouping → sightings → coverage → events → rules → alerts) into a **separate database per uploaded video** (`data/uploads/<video_hash>.db`). Never write to the demo database.
- Persons get clothing colour from the upper half of their box (dark/light/colour bucket).

### 9.4 Fixed-camera mode (no telemetry uploaded)

An uploaded video has no drone telemetry, so the camera-to-ground maths can't run. In this mode:

- Assume a hovering drone looking down (camera roughly fixed for the clip).
- **Position = the bottom-centre pixel of the box, converted to metres with a single scale** `metres_per_pixel` (user-settable, default 0.05). The image becomes a flat local map.
- **Zones are drawn on the image**, not taken from `property_map.json`. Keep the UI simple, no drawing library: the user sets zones with sliders as rectangles in percent of the frame:
  - `outside` (default: bottom 20% of the frame),
  - `main_gate` (default: a thin band just above `outside`),
  - `restricted` (default: off; a rectangle the user can enable),
  - everything else inside = `driveway` (generic inside zone).
  A preview of the first frame with the zone overlay updates as sliders move.
- Coverage: the whole frame is covered for the whole clip (`state = hovering`).
- **Night rules:** the clip has no real clock. Add a "clip start time" input (default 23:58) so night rules can be demonstrated. Time of each frame = start time + video timestamp.
- Everything downstream (grouping, events, rules, frame index, agent) uses the **same code** as the simulated pipeline. Only the position source and the zone source change. Implement this by giving `zones.py` and `georef.py` a pluggable "zone map" and "position source" rather than duplicating logic.

### 9.5 Telemetry mode (optional, if a CSV is uploaded)

CSV columns: `time_s, lat, lon, altitude_m, heading_deg, pitch_deg` (one row per second or more; interpolate between rows). With it, use the existing `georef.pixel_to_ground` and `property_map.json` zones, exactly like the simulated pipeline. Provide a sample CSV in `data/samples/telemetry_example.csv` and document the format in the README.

### 9.6 Live updates in Streamlit

- Use `st.empty()` placeholders for the frame image, the live tables and the alert feed, updated every processed frame (throttle table redraws to at most 2 per second to keep it smooth).
- Process inside the Streamlit run with a **Stop** button (`st.session_state` flag checked each frame).
- After processing, cache the results by video hash (`@st.cache_data` + the per-video DB) so switching tabs doesn't reprocess.
- Show the detector speed (processed frames/s) and whether processing kept up with the video's real time at the chosen sampling rate.

### 9.7 Frame descriptions and video summary (AI, cached)

- Deterministic frame descriptions as before (`frame_index.describe_frame`) for every processed frame.
- **AI captions for keyframes:** pick up to 8 keyframes (frames where an event or alert happened, plus evenly spaced ones). Send each keyframe image (resized to 512 px, JPEG) to Gemini with a short prompt asking for one factual sentence about vehicles and people. Cache by image hash. Show them in the results panel and in the frame index. Without an API key, skip with a note.
- **One-sentence video summary** from the event/alert data + keyframe captions (reuse `summary.py`, add a video variant).
- Total AI calls per uploaded video must stay ≤ 12 (8 captions + summary + investigator for high/critical alerts, capped).

### 9.8 Sample video

The user will supply a short drone clip (cars and/or people, top-down or oblique, 20–90 s) and place it at `data/samples/sample_drone.mp4`. Add a **"Use sample video"** button so reviewers can try the tab without their own file. If the file is missing, hide the button and show a note. Do not download anything from the internet yourself.

### 9.10 Real drone data with telemetry: AU-AIR converter

The user has downloaded the **AU-AIR** dataset (real drone footage of road traffic in Aarhus, Denmark, with per-frame flight data). Use it to run the **full telemetry mode** (9.5) on real data, so the complete design (raw edge rows → ground positions → zones → IDs → events → alerts) is demonstrated on real footage, not only on simulation.

**Files (already in the project, do not download anything):**
- `data/auair/auair2019data.zip` (2.3 GB): 32,824 JPEG frames under `images/`, 1920×1080, named `frame_<session>_x_<index>.jpg`, e.g. `frame_20190829091111_x_0001973.jpg`.
- `data/auair/auair2019annotations.zip` (4 MB): contains `annotations.json`. Read both zips directly with `zipfile`; **do not unzip the 2.3 GB archive** to disk.
- Add `data/auair/*.zip` to `.gitignore` (far too big for GitHub / Streamlit Cloud).

**Annotation format (verified by inspecting the file):**
- Top-level keys: `info`, `licenses`, `categories`, `annotations`.
- `categories` (index = class id): `["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]`.
- Each item in `annotations` (one per frame):
  - `image_name`; `image_width:` (**note: the key really has a trailing colon**); `image_height`; `platform` ("Parrot Bebop 2").
  - `time`: dict `year, month, day, hour, min, sec, ms`. **The hour/min/sec are the session start and are the same for every frame of a session; `ms` is the offset from that start in milliseconds** (frame index × ~200 ms, i.e. frames are about **5 fps**). Frame time = session start + `ms`/1000 s. Verify this on a few frames before relying on it.
  - `latitude`, `longtitude` (**misspelled in the file**).
  - `altitude`: in **millimetres** (19921.6 = 19.9 m).
  - `linear_x/y/z`: drone velocity (m/s).
  - `angle_phi`, `angle_theta`, `angle_psi`: drone roll, pitch, yaw in **radians** (yaw = heading).
  - `bbox`: list of `{top, left, height, width, class}` in pixels: **ground-truth object boxes**.
- **Camera (gimbal) pitch is not in the data.** The paper says videos were filmed at 45°–90° camera angles. Make the pitch a per-clip setting (`auair.camera_pitch_deg`, default 90 = straight down) and add a short note in the UI/README that it is an assumption. If the scene clearly looks oblique, pick a value that makes ground positions of parked cars stay still while the drone moves, and record the chosen value and why in BUILD_LOG.
- Some sessions have duplicated frame indices (gap 0). Drop duplicates.

**Sessions available** (8; frames, altitude range, notable classes):

| Session | Frames | Altitude (m) | Notes |
|---|---|---|---|
| 20190829091111 | 2,592 | 12.7–29.4 | Many **humans** (2,085 boxes) + cars: best for people + vehicles |
| 20190905091750 | 5,734 | 3.3–12.7 | Low altitude, many cars/trucks/vans |
| 20190905103112 | 6,840 | 14.5–20.7 | Cars, trucks, vans |
| 20190905111947 | 771 | 8.4–30.5 | Short |
| 20190905112522 | 5,358 | 10.9–30.3 | Cars, vans, trucks |
| 20190905142119 | 2,962 | 10.0–30.6 | Cars, bicycles, humans |
| 20190905143505 | 1,580 | 2.8–29.7 | Gappy frame indices |
| 20190906150731 | 6,986 | 4.0–30.5 | Most varied |

**What to build:** `scripts/auair_to_clip.py`
1. `--list`: print the session table above (computed from the file) plus, for each session, the best 60–90 s window: consecutive frames (no gaps > 2), containing both humans and vehicles if possible, steady altitude.
2. `--session <id> --start <index> --seconds 60`: export that window as
   - `data/samples/auair_<session>_<start>.mp4` (H.264, 5 fps, resized to 1280×720 to keep it small; target < 30 MB),
   - `data/samples/auair_<session>_<start>_telemetry.csv` in the **9.5 format** (`time_s, lat, lon, altitude_m, heading_deg, pitch_deg`) built from the per-frame data (altitude mm → m, yaw rad → heading degrees, pitch from the setting),
   - `data/samples/auair_<session>_<start>_groundtruth.json` (boxes per frame, scaled to 1280×720, class names).
3. Pick a default window from session `20190829091111` (humans + cars) and generate it, so the app ships with one real clip + telemetry. Add it to the **"Use sample video"** button (9.8) as "Real drone clip (AU-AIR, with telemetry)".
4. **Property map for this clip:** AU-AIR shows roads, not a property. Create `config/property_map_auair.json` with zones laid over the clip's area in local metres (origin = first frame's GPS): `outside` = the road, `main_gate` = a strip where the road meets the side area/parking, `driveway`/`parking` = the side area, optional `restricted`. Make it plausible from the footage, and say in the UI: "zones drawn on a public road scene for demonstration".
5. Set the clip start time so night rules can be demonstrated (default start 23:58, user-adjustable, as in 9.4), and label it clearly as a demo time shift.

**Bonus: measure detector accuracy (good evidence for user requirement U3, "high precision").** AU-AIR has ground-truth boxes, so compare YOLO-nano detections against them on the sample clip: precision and recall at IoU ≥ 0.5, per class group (person, vehicle). Write the numbers to `data/samples/<clip>_detector_eval.json` and show them on the "Scale & design" tab and in the results panel. Expect modest numbers (COCO-trained model, aerial view). That is fine; report them honestly, with the note that fine-tuning on aerial data (VisDrone/AU-AIR) is the production fix.

**Licence and credit:** `annotations.json` lists Creative Commons **Attribution-NonCommercial(-ShareAlike)** licences. Non-commercial assignment use is fine. Credit the dataset in the app footer and README: *Bozcan & Kayacan, "AU-AIR: A Multi-modal UAV Dataset for Low Altitude Traffic Surveillance", ICRA 2020.*

**Optional (only if time remains): DJI `.SRT` telemetry.** Accept a DJI `.SRT` subtitle file as an alternative to the CSV in 9.5 (parse GPS, altitude and timestamps; formats vary by model, so handle `[latitude: ..] [longitude: ..] [rel_alt: ..]` and `GPS(lat,lon,alt)` styles). Note in the README that real DJI drones record this file next to each video.

### 9.11 Tests for Phase 9

- `test_yolo_onnx.py`: model loads; a synthetic image returns a list (possibly empty) without error; class mapping is correct; postprocessing (NMS) is unit-tested with hand-made boxes.
- `test_video_pipeline.py`: use a tiny generated video (OpenCV, ~3 s, a coloured rectangle moving from the `outside` band up into the inside area) with a **mock detector** that returns the rectangle's box. Assert: one object ID, an IN event, correct zone sequence, a NIGHT_ENTRY alert when the clip start time is 23:58, and that the demo database was not touched.
- `test_fixed_camera_zones.py`: slider rectangles convert correctly to zones; pixel → metres scaling is correct.
- `test_auair_converter.py`: using a tiny hand-made annotations JSON (3 frames, same field names and typos as the real file): altitude mm → m, yaw rad → degrees, frame time = session start + ms, `longtitude` / `image_width:` keys read correctly, duplicate frame indices dropped, telemetry CSV has the 9.5 columns. Do not depend on the 2.3 GB zip in tests.
- `test_detector_eval.py`: IoU, precision and recall computed correctly on hand-made boxes.

---

## Phase 10: "How it works" tab (make the design visible)

New **first** tab, **How it works**. Reviewers open the link before reading the report, so this tab must explain the system in under 2 minutes of scrolling. Clean layout, short text, visuals first.

### 10.1 Sections, top to bottom

1. **One-line pitch** and the 5 user requirements (low compute, low cost, high precision, clear IN/OUT logging, keeps context of objects), each with one line on how the design meets it (table from `BUILD_SPEC.md` Section 2.2).
2. **Architecture: edge senses, cloud reasons.** Show `assets/Vehicle information flow v6.png` (full width, with a caption). Below it, a 3-column summary: *Edge device* / *Upload* / *Cloud*: what each does, what runs where, and what still works offline.
3. **The data journey (interactive).** A selectbox of example objects from the demo (`truck-blue-1`, `person-dark-1`, `car-white-2`, `car-grey-1`) plus a time picker. For the chosen object at the chosen moment, show the same record transformed step by step, as connected cards (left to right or top to bottom):
   1. **Raw edge upload row** (time, type, colour, confidence, drone GPS, altitude, heading, pitch, box),
   2. **Ground position** (x, y in metres) and **zone** (calculated, not stored),
   3. **Object ID assigned** and why (same type + colour + plausible distance from the last sighting, or "new number because an identical object was elsewhere at the same time"),
   4. **Stored sightings row** (object_id, t, x_m, y_m): highlight that this is all that is stored,
   5. **Derived event** (IN/OUT/PARKED/LOITER, observed or inferred, with the window),
   6. **Alert** (if any) with rule, reason and the investigator's recommendation.
   This is the most important part of the tab. It must use **real data from the demo database**, not hard-coded text.
4. **Database design.** Show `assets/Data schema v2.png`, then live row counts of `sightings`, `coverage`, `alerts`, and 5 sample rows from each. Then a list **"Calculated on demand, never stored"**: zone, IN/OUT, PARKED/LOITER, first/last seen, video frame for a row, gap vs nothing happened, each with what it is calculated from.
5. **Where AI is used, and where it deliberately isn't.** Two columns:
   - **AI used:** Q&A agent (tool-calling loop), alert investigator agent, one-sentence summary, keyframe captions (Phase 9).
   - **Code, not AI, on purpose:** detection rules, IN/OUT, loitering, alerts, grouping. One reason each (cost per row, speed, repeatable results, testability).
   Leave a clearly marked placeholder text block `DESIGN_REASONS_PLACEHOLDER` that the user will replace with his own reasoning (keep the text in `config/how_it_works.yaml` so he can edit it without touching code).
6. **Design decisions and what changed along the way** (from the user's design process). Render as a vertical timeline, each item "First idea → problem found → final decision":
   - Identify vehicles by number plate → plates unreadable from the air → identify by type + colour (+ number only when two identical objects are seen at the same time).
   - Static camera at the gate → the drone actually flies patrols → telemetry-based ground positions; coverage table to know what was and wasn't watched.
   - IN/OUT from distance to camera → camera moves, and direction flips with drone position → IN/OUT from zone sequence (outside → inside).
   - Frame-difference check before the detector → pixel changes fire on shadows and miss "vehicle left" → detector runs first, change = detections changed.
   - Edge database + cloud database → two copies to keep in sync → one database in the cloud, edge keeps only an upload queue.
   - Store zone, events and vehicle summaries → redundant and can drift → store only object ID, time, position; calculate the rest.
   - AI model applies the rules → costly per row, slow, inconsistent, untestable → rules in code, written with AI help; the agent calls them as tools.
   - Colour agent for lighting → a fixed step, not a decision → white-balance step + confidence → "unknown".
   Keep the timeline text in `config/how_it_works.yaml` too, so the user can edit wording.
7. **Known limits** (existing list) + **identical vehicles at different times** with a placeholder `IDENTICAL_VEHICLE_IDEA_PLACEHOLDER` for the user's own proposed solution (also in `config/how_it_works.yaml`).

### 10.2 Assets

The user will copy these images into `assets/` (if missing, show a neat placeholder box with the file name instead of crashing):
- `Vehicle information flow v6.png`
- `Data schema v2.png`

### 10.3 Tests for Phase 10

- `test_how_it_works.py`: the data-journey function returns all six stages for `truck-blue-1` at one of its IN times, with values matching the database; missing assets don't raise; the YAML text file loads.

---

## Done when

- [ ] All old tests + new tests pass.
- [ ] "How it works" is the first tab, uses real data in the data journey, and shows both diagrams.
- [ ] Uploading a short drone clip shows live boxes, IDs, a growing sightings table and live alerts, then the results panel with summary and Q&A on that clip.
- [ ] The demo database is never modified by uploads.
- [ ] `requirements.txt` still has no `torch`/`ultralytics`; the app still starts on a fresh install and stays under 1 GB RAM while processing a 60 s clip at 2 fps.
- [ ] `docs/BUILD_LOG.md` gets Phase 9 and Phase 10 entries (appended **as each phase finishes**, not at the end), including deviations and which parts were AI-generated.
- [ ] No git commands were run.
