"""Stage B (YOLO) compared with Stage A (the dataset's labelled boxes) - BUILD_SPEC_V2 Section 5.

Works only from the two run folders (no dataset, no GPU needed):
  data/runs/<session>/A_annotated/  and  data/runs/<session>/B_yolo/
using each run's edge_rows.csv.gz (every box the edge uploaded, with the object
ID the cloud gave it), track.json (drone height per frame), cloud.db and report.json.

Four parts, each with a plain-English sentence:
  1. Detector accuracy: YOLO boxes vs the labelled boxes, frame by frame.
     Precision = share of YOLO boxes that match a label; recall = share of labels
     YOLO found. The spec's rule is "same type and IoU >= 0.5". AU-AIR's labels are
     loose (often about twice the object's size, see BUILD_LOG Phase 4), so a
     second rule is reported too: "same type and the YOLO box centre lies inside
     the label". Both overall, per type, and per drone height band.
  2. Downstream agreement: objects, events and alerts in A vs B, and how many
     Stage A objects Stage B found, missed or split into several IDs.
  3. Colour stability: for each object, how often its detections agree on one colour.
  4. Ground-position quality: the parked-object spread from the pitch calibration,
     and how far apart A and B place the same object.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from src.cloud.db import CloudDB
from src.cloud.pipeline import EDGE_ROWS_FILE, STAGES, read_edge_rows
from src.edge.class_mapping import iou
from src.models import Box

TYPES = ("person", "car", "van", "truck", "bus", "bike")
VEHICLES = {"car", "van", "truck", "bus"}
BANDS = (("under 10 m", 0.0, 10.0), ("10-20 m", 10.0, 20.0), ("over 20 m", 20.0, math.inf))
PLURAL = {"person": "people", "car": "cars", "van": "vans", "truck": "trucks", "bus": "buses", "bike": "bikes"}
RULES = {"iou50": "same type, IoU >= 0.5 (spec)", "centre": "same type, YOLO box centre inside the label"}


# ---------------------------------------------------------------------------
# 1. Detector accuracy
# ---------------------------------------------------------------------------

def _box(r: dict) -> Box:
    return Box(x=r["box_x"], y=r["box_y"], w=r["box_w"], h=r["box_h"])


def _centre_inside(p: Box, g: Box) -> bool:
    cx, cy = p.x + p.w / 2, p.y + p.h / 2
    return g.x <= cx <= g.x + g.w and g.y <= cy <= g.y + g.h


def _types_ok(pt: str, gt: str, any_vehicle: bool) -> bool:
    return pt == gt or (any_vehicle and pt in VEHICLES and gt in VEHICLES)


def match_frame(labels: list[dict], preds: list[dict], rule: str, any_vehicle: bool = False) -> list[tuple[int, int]]:
    """One-to-one matches (label index, prediction index), most confident predictions first."""
    used, pairs = set(), []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["confidence"]):
        p = preds[pi]
        pb = _box(p)
        best, best_gi = None, None
        for gi, g in enumerate(labels):
            if gi in used or not _types_ok(p["object_type"], g["object_type"], any_vehicle):
                continue
            gb = _box(g)
            v = iou(pb, gb)
            ok = v >= 0.5 if rule == "iou50" else _centre_inside(pb, gb)
            if ok and (best is None or v > best):
                best, best_gi = v, gi
        if best_gi is not None:
            used.add(best_gi)
            pairs.append((best_gi, pi))
    return pairs


def _pr(tp: int, n_pred: int, n_label: int) -> dict:
    return {"labels": n_label, "yolo_boxes": n_pred, "matched": tp,
            "precision": round(tp / n_pred, 3) if n_pred else None,
            "recall": round(tp / n_label, 3) if n_label else None}


def band_of(altitude: float) -> str:
    for name, lo, hi in BANDS:
        if lo <= altitude < hi:
            return name
    return BANDS[-1][0]


def detector_accuracy(label_rows: list[dict], pred_rows: list[dict], altitude: dict[int, float]) -> dict:
    by_frame_l, by_frame_p = defaultdict(list), defaultdict(list)
    for r in label_rows:
        by_frame_l[r["frame_no"]].append(r)
    for r in pred_rows:
        by_frame_p[r["frame_no"]].append(r)
    frames = sorted(set(altitude) | set(by_frame_l) | set(by_frame_p))
    out = {"frames": len(frames), "frames_by_band": dict(Counter(band_of(altitude.get(f, 0)) for f in frames))}
    for rule in RULES:
        for any_vehicle in (False, True):
            tp_t, nl_t, np_t = Counter(), Counter(), Counter()
            tp_b, nl_b, np_b = Counter(), Counter(), Counter()
            for f in frames:
                L, P = by_frame_l.get(f, []), by_frame_p.get(f, [])
                band = band_of(altitude.get(f, 0))
                for gi, pi in match_frame(L, P, rule, any_vehicle):
                    tp_t[L[gi]["object_type"]] += 1
                    tp_b[band] += 1
                for g in L:
                    nl_t[g["object_type"]] += 1
                    nl_b[band] += 1
                for p in P:
                    np_t[p["object_type"]] += 1
                    np_b[band] += 1
            key = rule + ("_any_vehicle" if any_vehicle else "")
            res = {"rule": RULES[rule] + (", any vehicle type counts" if any_vehicle else ""),
                   "overall": _pr(sum(tp_t.values()), sum(np_t.values()), sum(nl_t.values()))}
            if not any_vehicle:
                # Per type: recall counts labels of that type found; precision counts YOLO boxes of that type.
                res["by_type"] = {t: _pr(tp_t[t], np_t[t], nl_t[t]) for t in TYPES}
                res["by_height"] = {b: _pr(tp_b[b], np_b[b], nl_b[b]) for b, _, _ in BANDS}
            out[key] = res
    return out


# ---------------------------------------------------------------------------
# 2. Downstream agreement
# ---------------------------------------------------------------------------

def _parts(oid: str) -> tuple[str, str]:
    t, c, *_ = oid.split("-")
    return t, c


def _colours_ok(a: str, b: str) -> bool:
    return a == b or "unknown" in (a, b)


def _visits(pts: list, gap_s: float) -> list[list]:
    """Split one object's sightings (time order) into visits: a new visit after gap_s unseen."""
    out = []
    for s in pts:
        if out and (s.t - out[-1][-1].t).total_seconds() <= gap_s:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def match_objects(sight_a, sight_b, drone_at: dict, min_common: int = 3,
                  min_dist_m: float = 5.0, dist_frac: float = 0.15, visit_gap_s: float = 10.0) -> dict:
    """Match Stage A objects to Stage B objects: same type, compatible colour (equal, or
    either unknown), seen in the same frames, and placed within max(5 m, 15% of the
    distance to the start point) of each other in those frames.

    It is judged per VISIT (a stretch with no gap over visit_gap_s), because an ID is
    type + colour + number and is re-used for a different look-alike vehicle on a later
    visit in both stages. A visit is "found" when one B object matches it in
    >= min_common frames, "split" when two or more B objects do, "missed" otherwise.
    An A object is "missed" if all its visits are, "split" if any visit is split,
    and "found" otherwise."""
    b_at = defaultdict(list)
    for s in sight_b:
        b_at[s.t].append(s)
    a_by_obj = defaultdict(list)
    for s in sorted(sight_a, key=lambda s: s.t):
        a_by_obj[s.object_id].append(s)
    per_a, b_matched, visit_status = {}, Counter(), Counter()
    offsets, range_diffs = [], []
    for aid, pts in a_by_obj.items():
        at, ac = _parts(aid)
        v_status, b_all = [], set()
        for visit in _visits(pts, visit_gap_s):
            hits = Counter()
            pair_pts = defaultdict(list)
            for s in visit:
                lim = max(min_dist_m, dist_frac * math.hypot(s.x_m, s.y_m))
                best = None
                for b in b_at.get(s.t, []):
                    bt, bc = _parts(b.object_id)
                    if bt != at or not _colours_ok(ac, bc):
                        continue
                    dist = math.hypot(b.x_m - s.x_m, b.y_m - s.y_m)
                    if dist <= lim and (best is None or dist < best[0]):
                        best = (dist, b)
                if best:
                    hits[best[1].object_id] += 1
                    pair_pts[best[1].object_id].append((s, best[1], best[0]))
            good = {bid: n for bid, n in hits.items() if n >= min_common}
            for bid in good:
                b_matched[bid] += 1
                b_all.add(bid)
                for s, b, dist in pair_pts[bid]:
                    offsets.append(dist)
                    dx, dy = drone_at.get(s.t, (0.0, 0.0))
                    range_diffs.append(math.hypot(b.x_m - dx, b.y_m - dy) - math.hypot(s.x_m - dx, s.y_m - dy))
            st = "missed" if not good else ("split" if len(good) > 1 else "found")
            v_status.append(st)
            visit_status[st] += 1
        status = ("missed" if all(v == "missed" for v in v_status)
                  else "split" if "split" in v_status else "found")
        per_a[aid] = {"sightings": len(pts), "visits": len(v_status), "visit_status": dict(Counter(v_status)),
                      "b_ids": sorted(b_all), "status": status}
    b_ids = {s.object_id for s in sight_b}
    status = Counter(v["status"] for v in per_a.values())
    by_type = defaultdict(Counter)
    for aid, v in per_a.items():
        by_type[_parts(aid)[0]][v["status"]] += 1
    return {
        "a_objects": len(per_a), "found": status["found"], "split": status["split"], "missed": status["missed"],
        "a_visits": sum(visit_status.values()), "visits_found": visit_status["found"],
        "visits_split": visit_status["split"], "visits_missed": visit_status["missed"],
        "by_type": {t: dict(c) for t, c in sorted(by_type.items())},
        "b_objects": len(b_ids), "b_objects_matching_no_a_object": len(b_ids - set(b_matched)),
        "median_position_gap_m": round(statistics.median(offsets), 1) if offsets else None,
        "median_b_minus_a_distance_from_drone_m": round(statistics.median(range_diffs), 1) if range_diffs else None,
        "per_a_object": per_a,
    }


# ---------------------------------------------------------------------------
# 3. Colour stability
# ---------------------------------------------------------------------------

def colour_stability(rows: list[dict]) -> dict:
    """For each object: the share of its detections that agree on its most common colour."""
    by_obj = defaultdict(list)
    for r in rows:
        if r["object_id"]:
            by_obj[r["object_id"]].append(r["colour"])
    per, shares_all, shares_known = {}, [], []
    for oid, cols in sorted(by_obj.items()):
        c = Counter(cols)
        known = Counter({k: v for k, v in c.items() if k != "unknown"})
        top_all = c.most_common(1)[0][1] / len(cols)
        top_known = known.most_common(1)[0][1] / sum(known.values()) if known else None
        per[oid] = {"detections": len(cols), "most_common": c.most_common(1)[0][0],
                    "share_same_colour": round(top_all, 3), "share_unknown": round(c["unknown"] / len(cols), 3),
                    "share_same_among_known": None if top_known is None else round(top_known, 3)}
        shares_all.append(top_all)
        if top_known is not None:
            shares_known.append(top_known)
    n = sum(len(v) for v in by_obj.values())
    unknown = sum(v.count("unknown") for v in by_obj.values())
    return {
        "objects": len(per),
        "median_share_same_colour": round(statistics.median(shares_all), 3) if shares_all else None,
        "median_share_same_among_known": round(statistics.median(shares_known), 3) if shares_known else None,
        "objects_with_80pct_known_agreement": sum(1 for s in shares_known if s >= 0.8),
        "objects_with_known_colour": len(shares_known),
        "share_unknown_overall": round(unknown / n, 3) if n else None,
        "per_object": per,
    }


# ---------------------------------------------------------------------------
# Whole comparison
# ---------------------------------------------------------------------------

def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _load_run(folder: Path):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    rows = read_edge_rows(folder / EDGE_ROWS_FILE)
    track = json.loads((folder / "track.json").read_text(encoding="utf-8"))
    cols = track["columns"]
    tr = [dict(zip(cols, r)) for r in track["rows"]]
    db = CloudDB(folder / "cloud.db")
    return report, rows, tr, db


def compare_session(session: str, runs_base: Path, calibration: dict | None = None) -> dict:
    base = Path(runs_base) / session
    rep_a, rows_a, track, db_a = _load_run(base / STAGES["A"])
    rep_b, rows_b, _, db_b = _load_run(base / STAGES["B"])
    altitude = {r["frame_no"]: r["altitude_m"] for r in track}
    drone_at = {datetime.fromisoformat(r["time"]): (r["x_m"], r["y_m"]) for r in track}
    det = detector_accuracy(rows_a, rows_b, altitude)
    objects = match_objects(db_a.sightings(), db_b.sightings(), drone_at)
    db_a.close()
    db_b.close()
    downstream = {
        "objects": {"A": rep_a["objects"], "B": rep_b["objects"]},
        "objects_by_type": {"A": rep_a["objects_by_type"], "B": rep_b["objects_by_type"]},
        "events_by_type": {"A": rep_a["events_by_type"], "B": rep_b["events_by_type"]},
        "alerts_by_rule": {"A": rep_a["alerts_by_rule"], "B": rep_b["alerts_by_rule"]},
        "object_matching": {k: v for k, v in objects.items() if k != "per_a_object"},
    }
    cal = calibration or {}
    result = {
        "session": session,
        "role": rep_a.get("role"),
        "time_span": [rep_a["data_start"], rep_a["data_end"]],
        "detector": {"weights": rep_b.get("detector_weights"), "settings": rep_b.get("detector_settings"),
                     "device": rep_b.get("detector_device"), "edge_frames_per_s": rep_b.get("edge_frames_per_s")},
        "detector_accuracy": det,
        "downstream": downstream,
        "colour_stability": {"A": colour_stability(rows_a), "B": colour_stability(rows_b)},
        "ground_position": {
            "pitch_deg": cal.get("pitch_deg"), "hfov_deg": cal.get("hfov_deg"),
            "parked_tracks_used": cal.get("calibration", {}).get("parked_tracks_used"),
            "parked_spread_m": cal.get("calibration", {}).get("median_spread_m"),
            "reprojection_error_px": cal.get("calibration", {}).get("median_error_px"),
            "median_a_b_gap_m": objects["median_position_gap_m"],
            "median_b_minus_a_distance_from_drone_m": objects["median_b_minus_a_distance_from_drone_m"],
        },
        "object_matches": objects["per_a_object"],
    }
    result["interpretation"] = interpret(result)
    return result


# ---------------------------------------------------------------------------
# Plain-English sentences (built from the numbers, so they stay true on a re-run)
# ---------------------------------------------------------------------------

def interpret(r: dict) -> dict:
    d = r["detector_accuracy"]
    i50, cen, anyv = d["iou50"]["overall"], d["centre"]["overall"], d["centre_any_vehicle"]["overall"]
    bt = d["centre"]["by_type"]
    found = sorted(((t, v["recall"]) for t, v in bt.items() if v["labels"] >= 20 and v["recall"] is not None),
                   key=lambda x: -x[1])
    s1 = (f"By the spec's rule (IoU >= 0.5) YOLO found {_pct(i50['recall'])} of the labelled objects and "
          f"{_pct(i50['precision'])} of its boxes matched a label; because AU-AIR's labels are loose, counting a hit "
          f"when the YOLO box centre falls inside a label gives a fairer {_pct(cen['recall'])} found and "
          f"{_pct(cen['precision'])} correct.")
    if found:
        s1b = "By type (centre rule) it finds " + ", ".join(f"{_pct(rc)} of {PLURAL[t]}" for t, rc in found)
        if bt["van"]["labels"]:
            s1b += (f"; vans are never found as vans because COCO has no van class (allowing any vehicle type, "
                    f"{_pct(anyv['recall'])} of labels are found)")
        s1b += "."
    else:
        s1b = "There are too few labels per type to compare types."
    bands = [(b, v["recall"], v["labels"]) for b, v in d["centre"]["by_height"].items() if v["labels"]]
    if len(bands) >= 2:
        s1c = "By drone height (centre rule): " + ", ".join(f"{_pct(rc)} found at {b}" for b, rc, _ in bands) + "."
    elif bands:
        s1c = f"All labelled frames are at {bands[0][0]}, so height bands cannot be compared."
    else:
        s1c = ""
    if not d["frames_by_band"].get("under 10 m"):
        s1c += " The drone never flew below 10 m in this session."
    m = r["downstream"]["object_matching"]
    s2 = (f"Of {m['a_objects']} Stage A objects, Stage B found {m['found']}, split {m['split']} into several IDs and "
          f"missed {m['missed']} entirely; per visit, it found {m['visits_found']} of {m['a_visits']} visits, split "
          f"{m['visits_split']} and missed {m['visits_missed']}. {m['b_objects_matching_no_a_object']} of its "
          f"{m['b_objects']} IDs {'matches' if m['b_objects_matching_no_a_object'] == 1 else 'match'} no Stage A object (false detections such as signs, or vehicles placed too "
          f"differently to pair).")
    ca = r["colour_stability"]["A"]
    s3 = (f"For the median Stage A object, {_pct(ca['median_share_same_colour'])} of its detections share one colour "
          f"({_pct(ca['median_share_same_among_known'])} when 'unknown' readings are left out, and "
          f"{_pct(ca['share_unknown_overall'])} of all readings are 'unknown')")
    if (ca["median_share_same_among_known"] or 0) >= 0.85:
        s3 += (": when a colour is read it is consistent, but so many readings are 'unknown', and so many vehicles "
               "share a colour, that type + colour alone is a weak identity on this footage.")
    else:
        s3 += ": colour readings often disagree, so type + colour alone is a weak identity on this footage."
    g = r["ground_position"]
    s4 = (f"With the calibrated pitch of {g['pitch_deg']:.0f} deg, parked objects stay within a median "
          f"{g['parked_spread_m']} m of one spot as the drone moves" if g.get("pitch_deg") is not None else
          "No calibration figures were found")
    if g.get("median_a_b_gap_m") is not None:
        s4 += (f"; the same object is placed a median {g['median_a_b_gap_m']} m apart by the two stages, with Stage B "
               f"{abs(g['median_b_minus_a_distance_from_drone_m'])} m "
               f"{'farther from' if g['median_b_minus_a_distance_from_drone_m'] >= 0 else 'closer to'} the drone "
               f"(YOLO's tight boxes end higher in the picture than the loose labels).")
    else:
        s4 += "."
    return {"detector": " ".join([s1, s1b, s1c]).strip(), "downstream": s2, "colour": s3, "position": s4}


def _table(rows: list[list], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def to_markdown(r: dict) -> str:
    d, ds, it = r["detector_accuracy"], r["downstream"], r["interpretation"]
    L = [f"# Stage B (YOLO) vs Stage A (labelled boxes): session {r['session']} ({r['role']})", "",
         f"Real drone footage of public roads (AU-AIR), {r['time_span'][0][11:19]}-{r['time_span'][1][11:19]}. "
         f"Stage A uses the dataset's own labelled boxes as a perfect detector; Stage B runs "
         f"{r['detector']['weights']} (pre-trained on COCO, not fine-tuned) on the raw frames on "
         f"{r['detector']['device']}. Everything after detection is identical. Written by "
         f"`scripts/run_auair.py --compare`.", "",
         "## 1. Detector accuracy (YOLO vs the labelled boxes, frame by frame)", "", f"**{it['detector']}**", ""]
    rows = []
    for key in ("iou50", "centre", "iou50_any_vehicle", "centre_any_vehicle"):
        o = d[key]["overall"]
        rows.append([d[key]["rule"], o["labels"], o["yolo_boxes"], o["matched"], _pct(o["precision"]), _pct(o["recall"])])
    L += [_table(rows, ["Match rule", "Labels", "YOLO boxes", "Matched", "Precision", "Recall"]), ""]
    L += ["By type (labels of that type found; YOLO boxes of that type correct):", ""]
    rows = []
    for t in TYPES:
        a, c = d["iou50"]["by_type"][t], d["centre"]["by_type"][t]
        rows.append([t, a["labels"], a["yolo_boxes"], _pct(a["precision"]), _pct(a["recall"]),
                     _pct(c["precision"]), _pct(c["recall"])])
    L += [_table(rows, ["Type", "Labels", "YOLO boxes", "Precision IoU", "Recall IoU", "Precision centre",
                        "Recall centre"]), ""]
    L += ["By drone height:", ""]
    rows = []
    for b, _, _ in BANDS:
        a, c = d["iou50"]["by_height"][b], d["centre"]["by_height"][b]
        rows.append([b, d["frames_by_band"].get(b, 0), a["labels"], _pct(a["precision"]), _pct(a["recall"]),
                     _pct(c["precision"]), _pct(c["recall"])])
    L += [_table(rows, ["Height", "Frames", "Labels", "Precision IoU", "Recall IoU", "Precision centre",
                        "Recall centre"]), ""]
    L += ["## 2. Downstream agreement (same cloud pipeline on both)", "", f"**{it['downstream']}**", ""]
    keys = sorted(set(ds["events_by_type"]["A"]) | set(ds["events_by_type"]["B"]))
    rows = [["Objects (IDs)", ds["objects"]["A"], ds["objects"]["B"]]]
    rows += [[f"Event {k}", ds["events_by_type"]["A"].get(k, 0), ds["events_by_type"]["B"].get(k, 0)] for k in keys]
    keys = sorted(set(ds["alerts_by_rule"]["A"]) | set(ds["alerts_by_rule"]["B"]))
    rows += [[f"Alert {k}", ds["alerts_by_rule"]["A"].get(k, 0), ds["alerts_by_rule"]["B"].get(k, 0)] for k in keys]
    L += [_table(rows, ["", "Stage A", "Stage B"]), ""]
    m = ds["object_matching"]
    L += ["Object matching (same type, colour equal or unknown, same frames, within max(5 m, 15% of the distance to "
          "the start point), in at least 3 frames of one visit). An object is split if any of its visits "
          "matched two or more Stage B IDs:", ""]
    rows = [[t, c.get("found", 0), c.get("split", 0), c.get("missed", 0)] for t, c in m["by_type"].items()]
    rows.append(["**all**", m["found"], m["split"], m["missed"]])
    L += [_table(rows, ["Stage A type", "Found by B", "Split into several B IDs", "Missed by B"]), "",
          f"Per visit (a stretch seen without a gap over 10 s): {m['a_visits']} Stage A visits, "
          f"{m['visits_found']} found, {m['visits_split']} split, {m['visits_missed']} missed. An ID is type + "
          f"colour + a number and is re-used for a look-alike on a later visit, so visits are the fairer unit.", ""]
    L += ["## 3. Colour stability", "", f"**{it['colour']}**", ""]
    rows = []
    for st in ("A", "B"):
        c = r["colour_stability"][st]
        rows.append([st, c["objects"], _pct(c["median_share_same_colour"]), _pct(c["median_share_same_among_known"]),
                     f"{c['objects_with_80pct_known_agreement']} of {c['objects_with_known_colour']}",
                     _pct(c["share_unknown_overall"])])
    L += [_table(rows, ["Stage", "Objects", "Median share, one colour", "Same, known readings only",
                        "Objects with >= 80% agreement", "Readings 'unknown'"]), ""]
    g = r["ground_position"]
    L += ["## 4. Ground-position quality", "", f"**{it['position']}**", "",
          _table([["Calibrated camera pitch", f"{g['pitch_deg']} deg"],
                  ["Field of view", f"{g['hfov_deg']} deg"],
                  ["Parked objects used for calibration", g["parked_tracks_used"]],
                  ["Parked-object spread (median)", f"{g['parked_spread_m']} m"],
                  ["Reprojection error (median)", f"{g['reprojection_error_px']} px"],
                  ["Same object, A vs B position gap (median)", f"{g['median_a_b_gap_m']} m"],
                  ["Stage B minus Stage A distance from the drone (median)",
                   f"{g['median_b_minus_a_distance_from_drone_m']} m"]], ["Measure", "Value"]), ""]
    return "\n".join(L)


def write_comparison(session: str, runs_base: Path, calibration: dict | None = None) -> dict:
    r = compare_session(session, runs_base, calibration)
    base = Path(runs_base) / session
    (base / "comparison.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    (base / "comparison.md").write_text(to_markdown(r), encoding="utf-8")
    return r
