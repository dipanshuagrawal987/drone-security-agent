"""Run the whole system on a simulated night and print a short report.

Steps: generate scenario (if missing) -> edge -> upload queue -> cloud ->
alert investigator (high/critical only) -> one-sentence summary.

Usage (from the repository root):
    python scripts/run_pipeline.py --scenario night_demo
    python scripts/run_pipeline.py --demo        # rebuild the copy shipped in data/demo/
    python scripts/run_pipeline.py --offline     # never call the AI, use templates
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.investigator import run_investigations  # noqa: E402
from src.agent.llm import LLM, set_llm  # noqa: E402
from src.agent.summary import one_sentence_summary  # noqa: E402
from src.cloud.events import derive_events, derive_logs  # noqa: E402
from src.cloud.pipeline import run_scenario_pipeline  # noqa: E402
from src.config import DATA_DIR, DEMO_DIR, SCENARIOS_DIR  # noqa: E402
from src.sim.render import ensure_scenario  # noqa: E402


def acceptance_checks(db) -> list[tuple[bool, str]]:
    """The checklist from the build spec, verified against the results."""
    evs = derive_events(db)
    alerts = db.alerts()
    rules = {(a.object_id, a.rule_id) for a in alerts}
    truck = [e for e in evs if e.object_id == "truck-blue-1"]
    grey_in = [e for e in evs if e.object_id == "car-grey-1" and e.type == "IN"]
    loiter = [a for a in alerts if a.rule_id == "PERSON_LOITER" and a.severity == "high"]
    cw2 = db.sightings(object_id="car-white-2")
    cw1_same = {s.t for s in db.sightings(object_id="car-white-1")} & {s.t for s in cw2}
    return [
        (sum(e.type == "IN" for e in truck) == 2 and sum(e.type == "OUT" for e in truck) == 2
         and ("truck-blue-1", "REPEAT_ENTRY") in rules,
         "Blue truck: 2 entries, 2 exits, REPEAT_ENTRY alert"),
        (bool(loiter) and all(a.t.hour in (23, 0) for a in loiter),
         "Person loitering at main gate around midnight: high alert"),
        (bool(cw2) and bool(cw1_same), "Second white car got its own ID (car-white-2) while the first was parked"),
        (bool(grey_in) and grey_in[0].inferred, "Grey car: inferred IN with a time window inside the recharge absence"),
        (any(a.rule_id == "RESTRICTED_NIGHT" for a in alerts) and any(a.rule_id == "EDGE_BACKUP" for a in alerts),
         "Restricted-area intrusion: critical alert from both the edge and the cloud"),
        (not [e for e in evs if e.object_id == "car-red-1" and e.type == "IN"],
         "Red car on the road: no IN event"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="night_demo")
    ap.add_argument("--demo", action="store_true", help="write to data/demo/ (the copy the app ships with)")
    ap.add_argument("--offline", action="store_true", help="do not call the Gemini API")
    args = ap.parse_args()

    t0 = time.time()
    folder = ensure_scenario(args.scenario)
    if args.demo:
        out_db, track, alarms, cache = (DEMO_DIR / "cloud.db", DEMO_DIR / "drone_track.json",
                                        DEMO_DIR / "edge_alarms.jsonl", DEMO_DIR / "cache")
    else:
        out_db, track, alarms, cache = (DATA_DIR / "cloud.db", DATA_DIR / args.scenario / "drone_track.json",
                                        DATA_DIR / "edge_alarms.jsonl", DATA_DIR / "cache")
    set_llm(LLM(cache_dir=cache, api_key="" if args.offline else None))

    db, report = run_scenario_pipeline(folder, db_path=out_db, track_path=track, alarm_path=alarms)
    t_pipe = time.time() - t0
    n_inv = run_investigations(db, force_offline=args.offline)
    summary = one_sentence_summary(db, force_offline=args.offline, refresh=True)
    total = time.time() - t0

    print("=" * 78)
    print(f"Drone Security Analyst - run report ({args.scenario})")
    print("=" * 78)
    print(f"Summary [{summary['mode']}]: {summary['text']}")
    print()
    print(f"Frames processed : {report['edge']['frames_processed']}   detections: {report['edge']['detections']}")
    print(f"Sightings stored : {report['sightings']}   objects: {report['objects']}   events: {report['events']}")
    print(f"Alerts           : {report['alerts']}   investigated (high/critical): {n_inv}")
    print(f"Colour flips fixed: {report['colour_flips_fixed']}   noise detections dropped: {report['noise_detections_dropped']}")
    print(f"Max upload delay : {report['max_upload_delay_s']:.0f} s (internet outage)")
    print(f"Edge peak RAM    : {report['edge']['peak_rss_mb']:.0f} MB (whole process)")
    print(f"Time             : pipeline {t_pipe:.1f} s, total {total:.1f} s")
    print()
    print("Objects:", ", ".join(db.object_ids()))
    print()
    print("Sample log lines:")
    logs = derive_logs(db)
    shown = [entry for entry in logs if entry.kind in ("SPOTTED", "IN", "OUT")][:8]
    for entry in shown:
        print("  " + entry.text)
    print()
    print("Events (IN/OUT):")
    for e in derive_events(db):
        if e.type in ("IN", "OUT"):
            from src.cloud.formatting import event_line
            print("  " + event_line(e, db.settings))
    print()
    print("All alerts:")
    for a in db.alerts():
        print(f"  [{a.severity.upper():8}] {a.t:%H:%M} {a.message}   ({a.rule_id}, {a.source})")
    print()
    print("Acceptance checks:")
    for ok, text in acceptance_checks(db):
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    print()
    print(f"Database: {out_db}")


if __name__ == "__main__":
    main()
