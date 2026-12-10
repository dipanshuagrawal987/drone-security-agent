"""Calibrates the camera pitch of AU-AIR sessions and sets their flight start point.

AU-AIR does not record how far down the camera points. This script finds it
from parked objects (see src/cloud/calibration.py for the method) and writes,
per session, into config/auair_sessions.yaml:
  * reference_point - GPS of the session's first frame ("flight start point")
  * pitch_deg       - the calibrated camera pitch
  * hfov_deg        - the camera's horizontal field of view
  * calibration     - the numbers behind the choice
It also saves the evidence plot data/runs/<session>/calibration.png and the
full numbers in data/runs/<session>/calibration.json.

    python scripts/calibrate_pitch.py                      # primary + secondary sessions
    python scripts/calibrate_pitch.py --session 20190829091111

Needs the AU-AIR zips in data/auair/ (reads them directly, never unzips).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.cloud.calibration import calibrate, ground_points, image_tracks  # noqa: E402
from src.cloud.camera import CameraModel  # noqa: E402
from src.config import SESSIONS_FILE, get_auair_sessions, get_settings  # noqa: E402
from src.edge.auair_source import AuairDataset  # noqa: E402

PITCHES = list(range(10, 91, 5))
HFOVS = [60, 70, 80, 90, 100, 110]
HFOV_CLEAR_GAIN = 0.15      # another field of view is used only if it lowers the error by 15%+

HEADER = """\
# Per-session settings for the AU-AIR real drone dataset.
# Written by scripts/calibrate_pitch.py (BUILD_SPEC_V2 Sections 4.3 and 4.4); you may edit
# by hand, the script keeps sessions it is not asked to recalibrate.
#
# reference_point: the GPS position of the session's first frame, called the
#   "flight start point" everywhere. It stands in for where a docked drone would
#   be based. All ground positions are in metres east (x) / north (y) of it.
# pitch_deg: camera pitch below the horizon. AU-AIR does not record it, so it is
#   calibrated from parked objects (see calibration.* and data/runs/<session>/calibration.png).
# hfov_deg: horizontal field of view of the camera.
"""


def calibrate_session(ds: AuairDataset, session: str, role: str, settings: dict) -> dict:
    frames = list(ds.iter_frames(session))
    first = frames[0]
    origin = {"lat": first.telemetry.lat, "lon": first.telemetry.lon}
    w, h = first.image_width, first.image_height
    tracks = image_tracks(frames, min_iou=0.1, max_gap_s=3.0)
    cam = settings["camera"]
    base = CameraModel(w, h, float(cam["hfov_deg"]), float(cam["max_range_m"]))
    res = calibrate(tracks, origin, w, h, pitches=PITCHES, hfovs=HFOVS, base_camera=base,
                    stationary_max_px=20.0, min_alt_range_m=1.0)

    # The field of view is kept at the configured value unless another one clearly helps.
    default_h = float(cam["hfov_deg"])
    best_default = min(PITCHES, key=lambda p: (res.table[(default_h, p)], abs(p - 60)))
    err_default = res.table[(default_h, best_default)]
    hfov, pitch = default_h, best_default
    if res.median_error_px < (1 - HFOV_CLEAR_GAIN) * err_default:
        hfov, pitch = res.hfov_deg, res.pitch_deg
    err, spread = res.table[(hfov, pitch)], res.spread_table[(hfov, pitch)]
    per_track_best = [min(d["error_by_pitch"], key=d["error_by_pitch"].get) for d in res.per_track]

    out_dir = ROOT / "data" / "runs" / session
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot(out_dir / "calibration.png", session, role, res, hfov, pitch, tracks, origin, w, h, base,
          per_track_best)
    details = {
        "session": session, "frames": len(frames), "image_tracks": len(tracks),
        "tracks_used": res.tracks_used, "pitch_deg": pitch, "hfov_deg": hfov,
        "median_error_px": round(err, 2), "median_spread_m": round(spread, 2),
        "best_overall": {"pitch_deg": res.pitch_deg, "hfov_deg": res.hfov_deg,
                         "median_error_px": round(res.median_error_px, 2)},
        "error_px_table": {f"hfov{hh}": {str(p): round(res.table[(hh, p)], 2) for p in PITCHES} for hh in HFOVS},
        "spread_m_table": {f"hfov{hh}": {str(p): round(res.spread_table[(hh, p)], 2) for p in PITCHES} for hh in HFOVS},
        "per_track": res.per_track,
    }
    (out_dir / "calibration.json").write_text(json.dumps(details, indent=1, default=str), encoding="utf-8")
    print(f"{session} ({role}): {len(frames)} frames, {len(tracks)} image tracks, "
          f"{res.tracks_used} parked tracks used")
    print(f"   pitch {pitch:.0f} deg, field of view {hfov:.0f} deg: median error {err:.1f} px, "
          f"median spread {spread:.2f} m")
    print("   error by pitch (fov %.0f): " % hfov + " ".join(f"{p}:{res.table[(hfov, p)]:.1f}" for p in PITCHES))
    return {
        "role": role,
        "reference_point": {"lat": round(origin["lat"], 9), "lon": round(origin["lon"], 9),
                            "label": "flight start point", "time": first.time.isoformat()},
        "pitch_deg": float(pitch),
        "hfov_deg": float(hfov),
        "calibration": {
            "method": "parked-object reprojection error (scripts/calibrate_pitch.py)",
            "date": date.today().isoformat(),
            "parked_tracks_used": res.tracks_used,
            "median_error_px": round(err, 1),
            "median_spread_m": round(spread, 2),
            "per_track_best_pitch_median": float(np.median(per_track_best)) if per_track_best else None,
            "pitches_tried": f"{PITCHES[0]}-{PITCHES[-1]} in {PITCHES[1] - PITCHES[0]} deg steps",
            "fovs_tried": list(HFOVS),
        },
    }


def _plot(path, session, role, res, hfov, pitch, tracks, origin, w, h, base, per_track_best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for hh in HFOVS:
        ys = [res.table[(hh, p)] for p in PITCHES]
        ax[0].plot(PITCHES, ys, marker="o" if hh == hfov else None, lw=2.5 if hh == hfov else 1,
                   label=f"field of view {hh} deg" + (" (used)" if hh == hfov else ""))
    ax[0].axvline(pitch, color="k", ls="--", lw=1)
    ax[0].set(xlabel="camera pitch (deg below horizon)", ylabel="median reprojection error (px)",
              title="1. How well one ground spot explains each\nparked object's boxes (lower = better)")
    ax[0].legend(fontsize=7)
    ax[0].set_ylim(0, min(60, max(v for v in res.table.values() if np.isfinite(v)) * 1.1))

    ys = [res.spread_table[(hfov, p)] for p in PITCHES]
    ax[1].plot(PITCHES, ys, marker="o", color="tab:green")
    ax[1].axvline(pitch, color="k", ls="--", lw=1)
    ax[1].set(xlabel="camera pitch (deg)", ylabel="median spread of ground positions (m)",
              title=f"2. Spread of parked objects on the ground, field of view {hfov:.0f} deg\n(shrinks at steeper pitch just because the view gets smaller, so not used to choose)")
    ax[1].title.set_fontsize(9)
    ax[1].set_ylim(0, min(15, max(v for v in ys if np.isfinite(v)) * 1.1))

    ax[2].hist(per_track_best, bins=np.arange(7.5, 95, 5), color="tab:purple", edgecolor="white")
    ax[2].axvline(pitch, color="k", ls="--", lw=1, label=f"chosen {pitch:.0f} deg")
    ax[2].set(xlabel="best pitch for that object alone (deg)", ylabel="parked objects",
              title=f"3. Each parked object's own best pitch\n({res.tracks_used} objects)")
    ax[2].legend()
    ax[2].yaxis.get_major_locator().set_params(integer=True)
    fig.suptitle(f"AU-AIR session {session} ({role}): camera-pitch calibration from parked objects. "
                 f"Chosen: pitch {pitch:.0f} deg, field of view {hfov:.0f} deg", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", action="append", help="session id (repeatable); default primary + secondary")
    args = ap.parse_args()
    roles = {s["auair"]["primary_session"]: "primary", s["auair"]["secondary_session"]: "secondary"}
    sessions = args.session or list(roles)
    ds = AuairDataset(settings=s)
    existing = get_auair_sessions()
    for sess in sessions:
        existing[sess] = calibrate_session(ds, sess, roles.get(sess, "other"), s)
    SESSIONS_FILE.write_text(HEADER + yaml.safe_dump({"sessions": existing}, sort_keys=False, allow_unicode=True),
                             encoding="utf-8")
    print(f"Wrote {SESSIONS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
