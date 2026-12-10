"""Gemini's short description of detected objects, on the laptop, once per run (BUILD_SPEC_V3 Section 5).

"YOLO identifies, Gemini briefly elaborates." Because the free tier allows only about 20
requests per day per model, Gemini is asked once, at upload time, never by the hosted app:

1. Keyframes: up to describe.max_calls frames where NEW detections appear (more of a type
   than in the previous second), spread across the run.
2. For each keyframe: the frame (768 px) with its detections numbered, and the list
   "1: car (YOLO 0.81)". Gemini returns one short factual line per number, as JSON.
3. descriptions.json: [{row_id, frame_no, time, text, model}], keyed by the edge row_id.
   The cloud maps row_id -> object ID later, so each object gets its own descriptions.

The numbered keyframes (keyframes/) and a small crop per described detection (crops/) are
saved in the package. They prove what Gemini was shown, and let --describe-only retry
later without the original frames. With no key, or when the quota runs out, the rest is
marked "pending" and the run is still pushed.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from src.agent.llm import LLMUnavailable, get_llm
from src.cloud.uploads import load_run
from src.models import UploadRow
from src.tools import console as C

PENDING = "pending"

SYSTEM_PROMPT = """You describe objects seen by a security drone's camera, looking down at public roads.
The image has numbered boxes found by an object detector. For EACH number, write one short factual line
(at most 15 words): for a vehicle its type, colour and what it is doing (parked, driving, turning);
for a person their clothing and what they are doing. Describe only what is visible. Do not guess
identities, number plates, faces, brands or intentions. If a box shows nothing clear, say "unclear".
Reply with JSON only: {"items": [{"n": 1, "text": "..."}, ...]}"""


# ---------------------------------------------------------------------------
# 1. Keyframes
# ---------------------------------------------------------------------------

def new_detection_counts(rows: list[UploadRow]) -> dict[int, int]:
    """frame_no -> how many detections are new compared with the previous second
    (per type: this frame's count minus the highest count in the second before)."""
    by_frame: dict[int, list[UploadRow]] = defaultdict(list)
    for r in rows:
        by_frame[r.frame_no].append(r)
    frames = sorted(by_frame, key=lambda f: by_frame[f][0].time)
    out = {}
    for i, f in enumerate(frames):
        t = by_frame[f][0].time
        now = Counter(r.object_type for r in by_frame[f])
        before: Counter = Counter()
        for g in reversed(frames[:i]):
            if t - by_frame[g][0].time > timedelta(seconds=1):
                break
            c = Counter(r.object_type for r in by_frame[g])
            for k, v in c.items():
                before[k] = max(before[k], v)
        out[f] = sum(max(0, n - before[k]) for k, n in now.items())
    return out


def select_keyframes(rows: list[UploadRow], max_calls: int) -> list[int]:
    """Up to max_calls frame numbers with new detections, spread across the run."""
    if not rows or max_calls <= 0:
        return []
    new = new_detection_counts(rows)
    total = Counter(r.frame_no for r in rows)
    time_of = {r.frame_no: r.time for r in rows}
    cands = [f for f, n in new.items() if n > 0]
    if not cands:
        return []
    t0, t1 = min(time_of.values()), max(time_of.values())
    span = max((t1 - t0).total_seconds(), 1e-6)
    bins: dict[int, list[int]] = defaultdict(list)
    for f in cands:
        bins[min(max_calls - 1, int((time_of[f] - t0).total_seconds() / span * max_calls))].append(f)
    def rank(f):
        return (new[f], total[f], -f)
    chosen = [max(fs, key=rank) for _, fs in sorted(bins.items())]
    rest = sorted((f for f in cands if f not in chosen), key=rank, reverse=True)
    chosen += rest[: max_calls - len(chosen)]
    return sorted(chosen[:max_calls], key=lambda f: time_of[f])


# ---------------------------------------------------------------------------
# 2. Keyframe images and crops (laptop only: needs OpenCV and the frames)
# ---------------------------------------------------------------------------

def build_keyframes(package: Path, frames_dir: Path, rows: list[UploadRow], telemetry_names: list[str],
                    settings: dict) -> list[dict]:
    """Write keyframes/*.jpg (numbered boxes) and crops/<row_id>.jpg. Returns the keyframe list."""
    import cv2
    import numpy as np

    from src.edge.upload_package import draw_detections, encode_jpeg

    d = settings["describe"]
    keyframes = select_keyframes(rows, int(d["max_calls"]))
    by_frame: dict[int, list[UploadRow]] = defaultdict(list)
    for r in rows:
        by_frame[r.frame_no].append(r)
    (package / "keyframes").mkdir(exist_ok=True)
    (package / "crops").mkdir(exist_ok=True)
    out = []
    for f in keyframes:
        dets = sorted(by_frame[f], key=lambda r: -(r.box.w * r.box.h))[: int(d["max_detections_per_keyframe"])]
        img = cv2.imdecode(np.frombuffer((Path(frames_dir) / telemetry_names[f]).read_bytes(), np.uint8),
                           cv2.IMREAD_COLOR)
        frame_w = img.shape[1]
        # Boxes are in the frame's own pixels (the edge reads the same images).
        kf = draw_detections(img, dets, frame_w, int(d["keyframe_width_px"]),
                             f"{dets[0].time:%H:%M:%S}  frame {f}", numbered=True)
        name = f"k{f:05d}.jpg"
        (package / "keyframes" / name).write_bytes(encode_jpeg(kf, 80))
        for r in dets:
            b = r.box
            pad_w, pad_h = b.w * 0.15, b.h * 0.15
            x0, y0 = max(0, int(b.x - pad_w)), max(0, int(b.y - pad_h))
            x1, y1 = min(img.shape[1], int(b.x + b.w + pad_w)), min(img.shape[0], int(b.y + b.h + pad_h))
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            s = int(d["crop_px"]) / max(crop.shape[:2])
            if s < 1:
                crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                                  interpolation=cv2.INTER_AREA)
            (package / "crops" / f"{r.row_id}.jpg").write_bytes(encode_jpeg(crop, 80))
        out.append({"frame_no": f, "time": dets[0].time.isoformat(), "file": name,
                    "numbers": {str(k): {"row_id": r.row_id, "type": r.object_type, "colour": r.colour,
                                         "confidence": round(r.confidence, 2)}
                                for k, r in enumerate(dets, 1)}})
    return out


# ---------------------------------------------------------------------------
# 3. Asking Gemini
# ---------------------------------------------------------------------------

def _parse(text: str, numbers: dict) -> dict[str, str]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON in the answer")
    items = json.loads(m.group(0)).get("items", [])
    out = {}
    for it in items:
        n, t = str(it.get("n")), " ".join(str(it.get("text", "")).split())
        if n in numbers and t:
            out[n] = t[:160]
    if not out:
        raise ValueError("the answer had no usable items")
    return out


def ask_keyframe(llm, package: Path, kf: dict) -> tuple[dict[str, str], str]:
    listing = "\n".join(f"{n}: {v['type']} (detector confidence {v['confidence']})" for n, v in kf["numbers"].items())
    img = (package / "keyframes" / kf["file"]).read_bytes()
    res = llm.generate(SYSTEM_PROMPT, [{"role": "user", "images": [img],
                                        "text": f"Numbered detections in this frame:\n{listing}"}],
                       json_output=True)
    return _parse(res.text, kf["numbers"]), res.model


def describe_run(package: Path, settings: dict, frames_dir: Path | None = None, skip: bool = False,
                 llm=None, show: bool = True) -> dict:
    """Write or complete descriptions.json for a run package. Returns the manifest's "gemini" info."""
    package = Path(package)
    run = load_run(package, settings)
    path = package / "descriptions.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    keyframes = state.get("keyframes")
    if keyframes is None:
        if frames_dir is None:
            frames_dir = Path(run.manifest.get("input", {}).get("frames_folder", ""))
        names = [line.split(",")[0] for line in (package / "telemetry.csv").read_text(encoding="utf-8").splitlines()[1:]]
        keyframes = build_keyframes(package, frames_dir, run.rows, names, settings)
    done = {d["row_id"]: d for d in state.get("descriptions", []) if d.get("text") != PENDING}
    calls = int(state.get("calls", 0))
    models = set(state.get("models", []))
    llm = llm or get_llm()
    if hasattr(llm, "max_wait_s"):
        llm.max_wait_s = 90.0
    problem = None
    if skip:
        problem = "skipped (--no-describe)"
    elif not getattr(llm, "available", False):
        problem = "no Gemini key (.streamlit/secrets.toml)"
    if show and not problem:
        C.info(f"keyframes:   {len(keyframes)} frames with new detections, spread across the run "
               f"(at most {settings['describe']['max_calls']} Gemini calls)")
    bar = C.Progress(len(keyframes), "keyframes") if show and not problem and keyframes else None
    for i, kf in enumerate(keyframes, 1):
        todo = [n for n, v in kf["numbers"].items() if v["row_id"] not in done]
        if todo and not problem:
            try:
                texts, model = ask_keyframe(llm, package, kf)
                calls += 1
                models.add(model)
                for n, t in texts.items():
                    v = kf["numbers"][n]
                    done[v["row_id"]] = {"row_id": v["row_id"], "frame_no": kf["frame_no"], "time": kf["time"],
                                         "text": t, "model": model}
            except LLMUnavailable as exc:
                problem = f"Gemini unavailable ({str(exc)[:120]})"
            except (ValueError, KeyError) as exc:
                if show:
                    C.warn(f"keyframe {kf['frame_no']}: Gemini's answer could not be read ({exc}); left pending")
        if bar:
            bar.update(i, f"| {len(done)} described")
    descriptions = []
    for kf in keyframes:
        for n, v in kf["numbers"].items():
            descriptions.append(done.get(v["row_id"]) or {"row_id": v["row_id"], "frame_no": kf["frame_no"],
                                                          "time": kf["time"], "text": PENDING, "model": None})
    pending = sum(d["text"] == PENDING for d in descriptions)
    status = ("no detections to describe" if not descriptions else
              f"{len(descriptions) - pending} described, {pending} pending" if pending else
              f"{len(descriptions)} described")
    info = {"status": status, "calls": calls, "models": sorted(m for m in models if m),
            "keyframes": len(keyframes), "described": len(descriptions) - pending, "pending": pending,
            "problem": problem, "updated": datetime.now().isoformat(timespec="seconds")}
    path.write_text(json.dumps({**info, "keyframes": keyframes, "descriptions": descriptions}, indent=1),
                    encoding="utf-8")
    man_path = package / "manifest.json"
    if man_path.exists():                       # --describe-only: keep the manifest in step
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["gemini"] = info
        man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    if show:
        if pending and problem:
            C.warn(f"{status}: {problem}.")
            C.info(f"retry later with:  python scripts/run_folder.py --describe-only {package.name}")
        else:
            C.ok(f"{status} with {calls} Gemini call(s) ({', '.join(info['models']) or 'cache'})")
            sample = next((d for d in descriptions if d["text"] != PENDING), None)
            if sample:
                C.info(f'example:     "{sample["text"]}"')
    return info
