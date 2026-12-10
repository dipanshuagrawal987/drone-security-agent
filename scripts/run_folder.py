"""Run the drone's edge on a folder of frames + a telemetry file (BUILD_SPEC_V3 Section 4).

    python scripts/run_folder.py --frames test_inputs/gate_demo/frames --telemetry test_inputs/gate_demo/telemetry.csv --name gate_demo

Steps, each with a header, a progress bar and a one-line result (made to be filmed):
  1. read and validate the input (frames folder + telemetry.csv)
  2. edge sensing: YOLO (GPU, CPU fallback) + colour on every frame -> raw facts
  3. Gemini: a short description of the detected objects on a few keyframes
  4. write the run package to data/uploads/<name>/ (under 10 MB)
  5. commit and push ONLY that folder to GitHub; the hosted dashboard then reasons on it

Options:
  --name NAME            run name (default: input folder name + date and time)
  --max-frames N         only the first N frames (a quick try)
  --no-describe          skip Gemini (descriptions are marked "pending")
  --no-push              keep the package on this computer only
  --describe-only NAME   retry Gemini for an existing run's pending descriptions, then push
  --push-only NAME       push an existing run package (e.g. after fixing a git problem)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.edge.telemetry_csv import TelemetryError  # noqa: E402
from src.tools import console as C  # noqa: E402

STEPS = 5


def describe_step(package: Path, settings: dict, skip: bool, frames_dir: Path | None = None) -> dict:
    """Step 3. Gemini: one short line per detection on a few keyframes (src/agent/describe.py)."""
    from src.agent.describe import describe_run
    return describe_run(package, settings, frames_dir=frames_dir, skip=skip, show=True)


def push_step(name: str, settings: dict, skip: bool) -> str | None:
    """Step 5. Commit and push only this run (built in V3 Phase 4)."""
    if skip:
        C.info("skipped (--no-push): the run stays on this computer only.")
        C.info(f"push it later with:  python scripts/run_folder.py --push-only {name}")
        return None
    try:
        from src.tools.git_push import push_run
    except ImportError:
        C.warn("automatic push is not available in this version yet.")
        return None
    return push_run(name, settings=settings, show=True)


def main() -> None:
    C.setup()
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, help="folder with the JPEG frames")
    ap.add_argument("--telemetry", type=Path, help="telemetry.csv (one row per frame)")
    ap.add_argument("--name", help="run name (default: input folder name + date and time)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-describe", action="store_true")
    ap.add_argument("--describe-only", metavar="NAME")
    ap.add_argument("--push-only", metavar="NAME")
    args = ap.parse_args()

    from src.edge.folder_run import (check_size, clean_name, default_name, package_dir, sense, validate,
                                     write_manifest)

    if args.push_only:
        name = clean_name(args.push_only)
        C.title(f"Push run '{name}' to GitHub")
        if not package_dir(name).exists():
            sys.exit(f"No run package at {package_dir(name)}.")
        commit = push_step(name, s, skip=False)
        final_box(name, s, commit, read_manifest(name))
        return
    if args.describe_only:
        name = clean_name(args.describe_only)
        C.title(f"Retry Gemini descriptions for run '{name}'")
        pkg = package_dir(name)
        if not pkg.exists():
            sys.exit(f"No run package at {pkg}.")
        C.step(1, 2, "Gemini: describe the detected objects")
        describe_step(pkg, s, skip=False)
        C.step(2, 2, "Push to GitHub")
        commit = push_step(name, s, skip=args.no_push)
        final_box(name, s, commit, read_manifest(name))
        return

    if not args.frames or not args.telemetry:
        ap.error("give --frames and --telemetry (or --describe-only / --push-only NAME)")
    name = clean_name(args.name) if args.name else default_name(args.frames)
    pkg = package_dir(name)
    C.title(f"Drone edge run '{name}': frames + telemetry in, analysis out")
    if pkg.exists():
        C.fail(f"a run named '{name}' already exists ({pkg}).")
        sys.exit("Choose another --name, or leave --name out to get a new dated name.")

    C.step(1, STEPS, "Read and validate the input")
    try:
        telemetry = validate(args.frames, args.telemetry)
    except TelemetryError as exc:
        C.fail(str(exc))
        sys.exit("Nothing was processed. Fix the input and run the command again.")

    C.step(2, STEPS, "Edge sensing: YOLO + colour on every frame (raw facts only, no IDs)")
    sensed = sense(args.frames, telemetry, pkg, s, max_frames=args.max_frames)

    C.step(3, STEPS, "Gemini: a short description of the detected objects")
    describe_info = (describe_step(pkg, s, skip=args.no_describe, frames_dir=args.frames) if sensed["rows"]
                     else {"status": "no detections"})

    C.step(4, STEPS, "Write the run package")
    manifest = write_manifest(pkg, name, args.frames, args.telemetry, telemetry, sensed, describe_info)
    ok, size = check_size(pkg, s)
    C.info(f"folder:      {pkg.relative_to(ROOT)}")
    files = sorted(p.name + ("/" if p.is_dir() else "") for p in pkg.iterdir())
    C.info("files:       " + ", ".join(files))
    if not ok:
        C.fail(f"{size}; it will not be pushed. Try --max-frames to make the run smaller.")
        sys.exit(1)
    C.ok(f"run package written ({size})")

    C.step(5, STEPS, "Push to GitHub (only this run's folder)")
    commit = push_step(name, s, skip=args.no_push)
    final_box(name, s, commit, manifest)


def read_manifest(name: str) -> dict | None:
    import json
    from src.edge.folder_run import package_dir
    p = package_dir(name) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def final_box(name: str, settings: dict, commit: str | None, manifest: dict | None) -> None:
    url = settings["upload"]["app_url"]
    lines = [f"Run:        {name}"]
    if manifest:
        e, i = manifest["edge"], manifest["input"]
        lines += [f"Input:      {i['frame_count']} frames, {i['duration_s']} s, {i['start'][11:19]}-{i['end'][11:19]}",
                  f"Detected:   {e['detections']} detections "
                  f"({', '.join(f'{k} {v}' for k, v in e['detections_by_type'].items()) or 'none'})",
                  f"Edge speed: {e['frames_per_s']} frames/s on {manifest['detector']['device'] or 'this computer'}",
                  f"Gemini:     {manifest['gemini'].get('status', '')}"]
    if commit:
        lines += ["", f"Pushed as {commit}. The dashboard will show run '{name}' in about 2-4 minutes:", url,
                  "Sidebar: 'Uploaded runs', then pick the run.",
                  "Not listed yet? Wait a minute and press 'Check for new runs'."]
    else:
        lines += ["", "Not pushed: the run is on this computer only.",
                  f"Push it with:  python scripts/run_folder.py --push-only {name}"]
    C.box(lines, "Result")


if __name__ == "__main__":
    main()
