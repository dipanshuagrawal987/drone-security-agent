"""Make a demo input from AU-AIR: a folder of frames + a telemetry CSV (BUILD_SPEC_V3 Section 3).

    python scripts/export_test_input.py --session 20190829091111 --start 1900 --seconds 60 --out test_inputs/gate_demo
    python scripts/export_test_input.py --list

It copies the frames of one window of a recorded flight from the AU-AIR image zip into
<out>/frames/ (original file names) and writes <out>/telemetry.csv with ONLY: image_name,
time, lat, lon, altitude_m (from millimetres), heading_deg (from angle_psi in radians).
No boxes and no object classes are written anywhere, so whatever is found later must
come from the detector (YOLO) running on the images.

--start is the frame's position in time order within the session (0 = first frame).
test_inputs/ is ignored by git: frames are large; only the run results are pushed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.edge.auair_source import AuairDataset  # noqa: E402
from src.edge.telemetry_csv import TelemetryRecord, write_telemetry  # noqa: E402


def export(ds: AuairDataset, session: str, start: int, seconds: float, out: Path) -> dict:
    """Write <out>/frames and <out>/telemetry.csv. Returns a small summary."""
    if session not in ds.sessions():
        raise SystemExit(f"Session {session} is not in the dataset. Use --list to see the sessions.")
    n = ds.frame_count(session)
    if not 0 <= start < n:
        raise SystemExit(f"--start must be between 0 and {n - 1} for session {session} ({n} frames).")
    out = Path(out)
    frames_dir = out / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    records: list[TelemetryRecord] = []
    t0 = None
    # with_annotations=False: the boxes are not even read into memory.
    for f in ds.iter_frames(session, start_index=start, with_annotations=False):
        t0 = t0 or f.time
        if f.time - t0 > timedelta(seconds=seconds):
            break
        (frames_dir / f.image_name).write_bytes(ds.read_image_bytes(f.image_name))
        tel = f.telemetry
        records.append(TelemetryRecord(image_name=f.image_name, time=f.time, lat=tel.lat, lon=tel.lon,
                                       altitude_m=tel.altitude_m, heading_deg=tel.heading_deg))
    write_telemetry(out / "telemetry.csv", records, include_pitch=False)
    size = sum(p.stat().st_size for p in frames_dir.iterdir())
    return {"frames": len(records), "seconds": round((records[-1].time - records[0].time).total_seconds(), 1),
            "start_time": records[0].time.isoformat(), "end_time": records[-1].time.isoformat(),
            "mb": round(size / 1e6, 1), "out": str(out)}


def windows(ds: AuairDataset, session: str, min_s: float = 60.0, max_gap_s: float = 1.0) -> list[dict]:
    """Stretches of the session with no frame gap over max_gap_s, at least min_s long."""
    frames = list(ds.iter_frames(session, with_annotations=False))
    out, start = [], 0
    for i in range(1, len(frames) + 1):
        end_here = i == len(frames) or (frames[i].time - frames[i - 1].time).total_seconds() > max_gap_s
        if end_here:
            dur = (frames[i - 1].time - frames[start].time).total_seconds()
            if dur >= min_s:
                alts = [f.telemetry.altitude_m for f in frames[start:i]]
                out.append({"start": start, "frames": i - start, "seconds": round(dur),
                            "time": frames[start].time.strftime("%H:%M:%S"),
                            "altitude_m": f"{min(alts):.0f}-{max(alts):.0f}"})
            start = i
    return out


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=s["auair"]["primary_session"])
    ap.add_argument("--start", type=int, default=0, help="position of the first frame in time order (0 = first)")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--out", type=Path, help="output folder, e.g. test_inputs/gate_demo")
    ap.add_argument("--list", action="store_true", help="list sessions and good windows (no gaps over 1 s)")
    args = ap.parse_args()
    ds = AuairDataset(settings=s)
    if args.list:
        print(f"{'session':16s} {'frames':>7s}  start time  good windows (start position: length, height)")
        for sess in ds.sessions():
            fr = list(ds.iter_frames(sess, with_annotations=False))
            w = windows(ds, sess)
            ws = "; ".join(f"--start {x['start']}: {x['seconds']} s at {x['time']}, {x['altitude_m']} m" for x in w[:4])
            mark = {s["auair"]["primary_session"]: " (primary)", s["auair"]["secondary_session"]: " (secondary)"}
            print(f"{sess:16s} {len(fr):7d}  {fr[0].time:%H:%M:%S}    {ws or 'none of 60 s without gaps'}"
                  f"{mark.get(sess, '')}")
        return
    if not args.out:
        raise SystemExit("Give --out, the folder to create (e.g. test_inputs/gate_demo), or use --list.")
    print(f"Exporting {args.seconds:.0f} s of AU-AIR session {args.session} from frame position {args.start} ...")
    r = export(ds, args.session, args.start, args.seconds, args.out)
    print(f"Done: {r['frames']} frames ({r['seconds']} s, {r['start_time'][11:19]} to {r['end_time'][11:19]}), "
          f"{r['mb']} MB")
    print(f"  {Path(r['out']) / 'frames'}      the images (original AU-AIR file names)")
    print(f"  {Path(r['out']) / 'telemetry.csv'}  time, GPS, height, heading only (no boxes, no classes)")


if __name__ == "__main__":
    main()
