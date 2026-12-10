"""Run the drone security pipeline on a real AU-AIR session (BUILD_SPEC_V2 4.6).

    python scripts/run_auair.py --session 20190829091111 --stage A   # the dataset's labelled boxes
    python scripts/run_auair.py --stage A                            # primary + secondary sessions
    python scripts/run_auair.py --session 20190829091111 --stage B   # YOLO26 nano on the raw frames (GPU)
    python scripts/run_auair.py --session 20190829091111 --compare   # Stage B vs A report (needs both runs)

Each run writes data/runs/<session>/<A_annotated|B_yolo>/ (database, drone
track, thumbnails, edge alarms, report.json) and prints: frames processed,
detections, rows uploaded, objects, events by type, alerts by rule and
processing speed. --log N also prints the first N event-log lines and the alerts.

Needs the AU-AIR zips in data/auair/ and config/auair_sessions.yaml
(made by scripts/calibrate_pitch.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cloud.derived import get_derived  # noqa: E402
from src.cloud.formatting import event_line, hhmmss  # noqa: E402
from src.cloud.pipeline import run_session  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.edge.auair_source import AuairDataset  # noqa: E402


def _counts(d: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "none"


def print_report(r: dict) -> None:
    np_ = r["rows_not_placed"]
    print(f"\n=== {r['session']} ({r['role']}), stage {r['stage_label']} ===")
    print(f"  time span:        {r['data_start'][11:19]} to {r['data_end'][11:19]} (real timestamps)")
    print(f"  frames processed: {r['frames_processed']}  ({r['frame_gaps']} gaps in the footage, "
          f"longest {r['longest_gap_s']} s)")
    print(f"  detections:       {r['detections']}  ({_counts(r['detections_by_type'])}); "
          f"colour unknown {100 * (r['colour_unknown_share'] or 0):.0f}%")
    print(f"  rows uploaded:    {r['rows_uploaded']}; not placed on the ground: "
          f"{np_['cut_off_by_frame_edge']} cut off by the frame edge, {np_['beyond_max_range']} too far, "
          f"{np_['too_wide_for_type']} too wide for their type, {np_['above_horizon']} above the horizon")
    print(f"  objects (IDs):    {r['objects']}  ({_counts(r['objects_by_type'])})")
    print(f"  events:           {r['events']}  ({_counts(r['events_by_type'])})")
    print(f"  alerts:           {r['alerts']}  ({_counts(r['alerts_by_rule'])})")
    print(f"                    by severity: {_counts(r['alerts_by_severity'])}; edge alarms {r['edge_alarms']}")
    if "thumbnails" in r:
        print(f"  thumbnails:       {r['thumbnails']} ({r['thumbs_mb']} MB"
              + (f"; {r['thumbs_skipped_budget']} skipped, size budget reached)" if r['thumbs_skipped_budget'] else ")"))
    if r.get("detector_device"):
        print(f"  detector:         {r['detector']} {r['detector_weights']} on {r['detector_device']}")
    print(f"  speed:            edge {r['edge_frames_per_s']} frames/s (reading images, detecting, colour), "
          f"cloud {r['cloud_seconds']} s, total {r['total_seconds']} s")


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", action="append", help="AU-AIR session (default: primary and secondary)")
    ap.add_argument("--stage", choices=["A", "B"], default="A")
    ap.add_argument("--compare", action="store_true",
                    help="write data/runs/<session>/comparison.md/.json from the A and B runs (no dataset or GPU needed)")
    ap.add_argument("--max-frames", type=int, help="only the first N frames (quick check)")
    ap.add_argument("--no-thumbs", action="store_true", help="skip the thumbnails")
    ap.add_argument("--log", type=int, default=0, help="print the first N event-log lines and all alerts")
    args = ap.parse_args()
    if args.compare:
        from src.cloud.compare import write_comparison
        from src.config import RUNS_DIR, session_config
        for sess in args.session or [s["auair"]["primary_session"], s["auair"]["secondary_session"]]:
            res = write_comparison(sess, RUNS_DIR, session_config(sess))
            print(f"\n=== {sess} ({res['role']}): Stage B (YOLO) vs Stage A (labelled boxes) ===")
            for k, v in res["interpretation"].items():
                print(f"  {k}: {v}")
            print(f"  saved: data/runs/{sess}/comparison.md and comparison.json")
        return
    ds = AuairDataset(settings=s)
    for sess in args.session or [s["auair"]["primary_session"], s["auair"]["secondary_session"]]:
        db, report = run_session(sess, args.stage, s, ds, max_frames=args.max_frames,
                                 thumbnails=not args.no_thumbs)
        print_report(report)
        print(f"  saved:            {Path(db.path).parent.relative_to(ROOT)}")
        if args.log:
            d = get_derived(db)
            print("\n  Event log (first %d):" % args.log)
            for e in d.events[:args.log]:
                print("    " + event_line(e, s))
            print("\n  Alerts:")
            for a in db.alerts():
                print(f"    {hhmmss(a.t)} [{a.severity}] {a.rule_id}: {a.message}")
        db.close()


if __name__ == "__main__":
    main()
