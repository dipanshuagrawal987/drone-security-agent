"""Benchmark: RAM and throughput numbers for the report (writes data/benchmark.json).

Measures, separately:
  * edge loop alone : frames/s, detections/s, peak RAM (psutil RSS)
  * cloud ingest    : rows/s, peak RAM, time to derive all events, database size
and estimates a real deployment (5 fps, 24 h).

Usage (from the repository root):
    python scripts/benchmark.py
    python scripts/benchmark.py --edge-only        # just the edge loop (e.g. inside Docker)
    python scripts/benchmark.py --limit-memory     # prints how to run the edge in a 4 GB container

To prove the edge fits a 4 GB device, run it in Docker with a hard memory cap:
    docker run --rm -it --memory=4g -v "%cd%":/app -w /app python:3.11-slim \
        sh -c "pip install -r requirements.txt && python scripts/benchmark.py --edge-only"
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psutil  # noqa: E402

from src.config import DATA_DIR, DEMO_DIR, get_settings  # noqa: E402
from src.sim.render import ensure_scenario  # noqa: E402

DOCKER_HELP = """Run the edge loop inside a container limited to 4 GB of RAM:

  docker run --rm -it --memory=4g --memory-swap=4g -v "${PWD}:/app" -w /app python:3.11-slim \\
      sh -c "pip install -r requirements.txt && python scripts/benchmark.py --edge-only"

(On Windows PowerShell use ${PWD}; on cmd.exe use %cd%.) If the edge needed more than
4 GB the container would be killed; the reported peak RAM shows how much headroom is left."""


class PeakRSS:
    """Samples this process's RAM in a background thread and keeps the peak."""

    def __init__(self, every_s: float = 0.02):
        self.proc = psutil.Process()
        self.every = every_s
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.every)

    def __enter__(self):
        self.base = self.proc.memory_info().rss
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def bench_edge(folder: Path) -> tuple[dict, list]:
    from src.edge.edge_runner import EdgeStats, run_edge
    from src.cloud.pipeline import default_outages
    s = get_settings()
    stats = EdgeStats()
    batches = []
    with PeakRSS() as mem:
        t0 = time.perf_counter()
        for b in run_edge(folder / "frames.jsonl", s, outages=default_outages(s),
                          alarm_path=DATA_DIR / "tmp" / "bench_alarms.jsonl", stats=stats):
            batches.append(b)
        dt = time.perf_counter() - t0
    return {"frames": stats.frames_processed, "detections": stats.detections, "seconds": round(dt, 2),
            "frames_per_s": round(stats.frames_processed / dt, 1),
            "detections_per_s": round(stats.detections / dt, 1),
            "peak_rss_mb": round(mem.peak / 1e6, 1),
            "rss_increase_mb": round((mem.peak - mem.base) / 1e6, 1),
            "note": "includes holding all upload batches in memory for the cloud benchmark"}, batches


def bench_cloud(batches: list) -> dict:
    from src.cloud.db import CloudDB
    from src.cloud.events import build_engine
    from src.cloud.pipeline import CloudPipeline
    s = get_settings()
    path = DATA_DIR / "tmp" / "bench.db"
    db = CloudDB(path, fresh=True)
    db.bulk_mode()
    rows = sum(len(b.rows) for b in batches)
    with PeakRSS() as mem:
        t0 = time.perf_counter()
        pipe = CloudPipeline(db, s, DATA_DIR / "tmp" / "bench_track.json")
        for b in batches:
            pipe.process_batch(b)
        report = pipe.finish("benchmark")
        ingest = time.perf_counter() - t0
        t1 = time.perf_counter()
        db.version += 1                       # force a fresh derivation
        build_engine(db)
        derive = time.perf_counter() - t1
    db.close()
    size = path.stat().st_size
    return {"rows": rows, "seconds": round(ingest, 2), "rows_per_s": round(rows / ingest, 1),
            "derive_events_s": round(derive, 3), "peak_rss_mb": round(mem.peak / 1e6, 1),
            "db_size_mb": round(size / 1e6, 2), "sightings": report["sightings"],
            "bytes_per_sighting": round(size / max(1, report["sightings"]), 1),
            "alerts": report["alerts"], "high_or_critical_alerts": None}


def estimates(edge: dict, cloud: dict) -> dict:
    fps = 5
    frames_day = fps * 24 * 3600
    rows_per_frame = edge["detections"] / max(1, edge["frames"])
    rows_day = int(frames_day * rows_per_frame)
    investigated_per_night = 6          # high + critical alerts in the demo night
    qa_questions, calls_per_question = 20, 3
    return {"fps": fps, "frames_per_day": frames_day, "objects_per_frame": round(rows_per_frame, 2),
            "rows_per_day": rows_day,
            "db_mb_per_day": round(rows_day * cloud["bytes_per_sighting"] / 1e6, 1),
            "rows_per_object_hour": fps * 3600,
            "ai_calls_per_day": investigated_per_night * 4 + qa_questions * calls_per_question + 1,
            "ai_calls_note": "investigator ~4 calls per high/critical alert, ~20 owner questions x ~3 calls, "
                             "1 summary; zero calls per frame"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edge-only", action="store_true")
    ap.add_argument("--limit-memory", action="store_true", help="show how to run under a 4 GB limit")
    args = ap.parse_args()
    if args.limit_memory:
        print(DOCKER_HELP)
        return
    (DATA_DIR / "tmp").mkdir(parents=True, exist_ok=True)
    folder = ensure_scenario("night_demo")
    edge, batches = bench_edge(folder)
    print(f"Edge : {edge['frames_per_s']:,.0f} frames/s, {edge['detections_per_s']:,.0f} detections/s, "
          f"peak RAM {edge['peak_rss_mb']:.0f} MB (+{edge['rss_increase_mb']:.0f} MB)")
    if args.edge_only:
        return
    cloud = bench_cloud(batches)
    print(f"Cloud: {cloud['rows_per_s']:,.0f} rows/s, peak RAM {cloud['peak_rss_mb']:.0f} MB, "
          f"events derived in {cloud['derive_events_s']:.2f} s, DB {cloud['db_size_mb']:.1f} MB")
    est = estimates(edge, cloud)
    print(f"Estimate at 5 fps: {est['rows_per_day']:,} rows/day, {est['db_mb_per_day']:.0f} MB/day, "
          f"~{est['ai_calls_per_day']} AI calls/day")
    out = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
                      f"{psutil.cpu_count(logical=True)} logical CPUs",
           "edge": edge, "cloud": cloud, "estimates": est}
    for p in (DATA_DIR / "benchmark.json", DEMO_DIR / "benchmark.json"):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Written to {DATA_DIR / 'benchmark.json'} (and a copy in data/demo/)")
    # Tidy up the scratch files this benchmark created (they are not needed afterwards).
    for name in ("bench.db", "bench_track.json", "bench_alarms.jsonl"):
        try:
            (DATA_DIR / "tmp" / name).unlink(missing_ok=True)
        except OSError:
            pass                              # e.g. file still open on Windows: harmless


if __name__ == "__main__":
    main()
