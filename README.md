# Drone Security Analyst Agent

A prototype for the FlytBase assignment. An **edge** program on the drone only *senses*
(what objects are in each frame, plus the drone's GPS, height and heading). A **cloud**
program does the *reasoning*: it turns those facts into object IDs, movement events and
alerts using plain, predictable rules. An **AI agent** (Google Gemini, free tier) answers
questions about the flight and reviews serious alerts.

> **Status: being rebuilt on real drone data (BUILD_SPEC_V2).**
> Phase 0 (clean-up) is done. The earlier version, which ran on a *simulated* night at a
> property, has been removed from the working files. It is still preserved in git
> history at commit `bcc1cd3` ("chore: snapshot before switching to AU-AIR real data").
> Most of the pipeline, the agents and the dashboard are being rewritten in Phases 1–7,
> so **they do not run right now**. Full step-by-step instructions (run the pipeline,
> compare detectors, open the dashboard, deploy) will be written in Phase 8.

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
| 2 | Camera-pitch calibration; movement relative to the flight start point; new events and alerts | next |
| 3 | Stage A: full run using the dataset's labelled boxes | |
| 4 | Stage B: the same pipeline with YOLO-nano on the raw frames (on the laptop GPU) | |
| 5 | Compare Stage B with Stage A | |
| 6 | Tests rewritten against small AU-AIR samples | |
| 7 | Dashboard (Data log + Chatbot) and agents | |
| 8 | Full README and build log | |

## What you can run right now

One-time setup, in PowerShell inside the project folder:

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements-local.txt
```

(`requirements-local.txt` is for your laptop: it adds OpenCV to read the AU-AIR
images. The online dashboard only needs the lighter `requirements.txt`.)

Then run the tests that apply so far: reading AU-AIR, class mapping, the Stage A edge,
colour, camera maths and GPS conversion. They use a 2 MB sample of 100 real frames in
`tests/fixtures/auair_mini/`, never the 2.3 GB dataset:

```powershell
pytest tests/test_auair_source.py tests/test_class_mapping.py tests/test_edge_stage_a.py tests/test_colour.py tests/test_camera.py tests/test_georef.py
```

(Plain `pytest` currently stops at `tests/test_formatting.py`: the log-line formatter still
uses the removed zones and is rewritten in Phase 2.)

## Where things are

```
config/settings.yaml   thresholds and settings
src/edge/              edge: detector, colour, upload queue, backup alarm (being adapted)
src/cloud/             cloud: camera maths, GPS conversion, object IDs, events, rules (being adapted)
src/agent/             Gemini wrapper, Q&A agent, alert investigator, summary (being adapted)
src/app/               dashboard (being rewritten as two pages: Data log and Chatbot)
tests/                 automatic tests
assets/                architecture diagrams
docs/BUILD_LOG.md      what was built in each phase, deviations, AI usage
BUILD_SPEC_V2.md       the current build specification
```

## Version control

From BUILD_SPEC_V2 on, Claude Code commits and pushes each finished phase to
<https://github.com/dipanshuagrawal987/drone-security-agent> (`main` branch) after its
tests pass and after checking that no secrets, dataset files or model weights are included.
