"""Plots object tracks relative to the flight start point (Stage A, ground-truth boxes).

Runs the edge (ground-truth "detector") and the cloud chain in memory for a
session, then saves data/runs/<session>/tracks.png:
  * left:  each object's path on the ground (metres east / north of the flight
           start point), the drone's own path, and the protected radius
  * right: each object's distance to the start point over time, with its
           events marked
and prints a short summary (objects, events, alerts).

    python scripts/plot_tracks.py                       # primary + secondary
    python scripts/plot_tracks.py --session 20190829091111 --top 12

Needs the AU-AIR zips and config/auair_sessions.yaml (scripts/calibrate_pitch.py).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cloud.camera import CameraModel  # noqa: E402
from src.cloud.chain import run_chain  # noqa: E402
from src.cloud.formatting import display_name, event_line  # noqa: E402
from src.cloud.georef import gps_to_local  # noqa: E402
from src.config import get_settings, session_config  # noqa: E402
from src.edge.auair_source import AuairDataset  # noqa: E402
from src.edge.backup_rule import BackupRule  # noqa: E402
from src.edge.detector import GroundTruthDetector  # noqa: E402
from src.edge.edge_runner import EdgeStats, run_edge  # noqa: E402

MARK = {"APPEARED": ("o", "green"), "LEFT_VIEW": ("x", "grey"), "APPROACHING": ("v", "tab:red"),
        "MOVING_AWAY": ("^", "tab:blue"), "STOPPED": ("s", "black"), "LOITER": ("*", "magenta")}


def run_session(session: str, settings: dict, ds: AuairDataset):
    sc = session_config(session)
    origin = sc["reference_point"]
    cam = CameraModel(settings["camera"]["width"], settings["camera"]["height"], sc["hfov_deg"],
                      settings["camera"]["max_range_m"])
    frames = list(ds.iter_frames(session, pitch_deg=sc["pitch_deg"]))
    stats = EdgeStats()
    batches = list(run_edge(frames, GroundTruthDetector(), ds, settings=settings,
                            backup=BackupRule(settings, origin, cam), stats=stats))
    drone = [gps_to_local(f.telemetry.lat, f.telemetry.lon, origin) for f in frames]
    return run_chain(batches, settings, origin, cam), drone, sc


def plot(path: Path, session: str, res, drone, sc, settings: dict, top: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = Counter(s.object_id for s in res.sightings)
    chosen = [oid for oid, _ in counts.most_common(top)]
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(1, 2, figsize=(17, 7.5), gridspec_kw={"width_ratios": [1, 1.35]})
    dx, dy = zip(*drone)
    ax[0].plot(dx, dy, color="0.6", lw=1, ls="--", label="drone path")
    r = float(settings["rules"]["protected_radius_m"])
    ax[0].add_patch(plt.Circle((0, 0), r, color="orange", alpha=0.12, label=f"protected radius {r:.0f} m"))
    ax[0].plot(0, 0, marker="P", color="orange", ms=14, mec="k", label="flight start point")
    for k, oid in enumerate(chosen):
        pts = res.motion[oid].points
        c = cmap(k % 20)
        for stretch in sorted({p.stretch for p in pts}):
            seg = [p for p in pts if p.stretch == stretch]
            ax[0].plot([p.sx_m for p in seg], [p.sy_m for p in seg], color=c, lw=1.4,
                       label=display_name(oid, settings) if stretch == pts[0].stretch else None)
        ax[1].plot([p.t for p in pts], [p.distance_m if True else 0 for p in pts], ".", ms=1.5, color=c)
        for e in res.motion[oid].events:
            m, col = MARK[e.type]
            near = min(pts, key=lambda p: abs((p.t - e.time).total_seconds()))
            ax[1].plot(e.time, near.distance_m, m, color=col, ms=6, mec="k", mew=0.4)
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set(xlabel="metres east of the flight start point", ylabel="metres north of the flight start point",
              title=f"Object paths on the ground ({len(chosen)} most-seen of {len(counts)} objects, smoothed)")
    ax[0].legend(fontsize=7, loc="best", ncol=2)
    ax[0].grid(alpha=0.3)
    for kind, (m, col) in MARK.items():
        ax[1].plot([], [], m, color=col, mec="k", mew=0.4, label=kind)
    ax[1].axhline(r, color="orange", lw=1, ls=":")
    ax[1].set(xlabel="time", ylabel="distance to the flight start point (m)",
              title="Distance to the start point over time, with events")
    ax[1].legend(fontsize=8, ncol=3)
    ax[1].grid(alpha=0.3)
    fig.suptitle(f"AU-AIR session {session} ({sc.get('role', '')}), Stage A (annotated boxes): pitch "
                 f"{sc['pitch_deg']:.0f} deg, field of view {sc['hfov_deg']:.0f} deg. Real footage of public "
                 f"roads; no zones, movement relative to the flight start point.", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=105)
    plt.close(fig)


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", action="append")
    ap.add_argument("--top", type=int, default=14, help="how many of the most-seen objects to draw")
    ap.add_argument("--show-events", type=int, default=0, help="also print the first N event lines")
    args = ap.parse_args()
    ds = AuairDataset(settings=s)
    for sess in args.session or [s["auair"]["primary_session"], s["auair"]["secondary_session"]]:
        res, drone, sc = run_session(sess, s, ds)
        ids = {x.object_id for x in res.sightings}
        print(f"{sess}: {res.rows} rows, {len(res.sightings)} sightings, {len(ids)} objects; "
              f"grouping {res.grouping_stats}")
        print("   events:", dict(Counter(e.type for e in res.events)))
        print("   alerts:", dict(Counter(a.rule_id for a in res.alerts)), f"(edge alarms {len(res.edge_alarms)})")
        for e in res.events[:args.show_events]:
            print("     ", event_line(e, s))
        out = ROOT / "data" / "runs" / sess / "tracks.png"
        plot(out, sess, res, drone, sc, s, args.top)
        print(f"   saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
