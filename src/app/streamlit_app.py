"""Drone Security Analyst - dashboard (Streamlit), two pages: Data log and Chatbot.

Run from the repository root:
    streamlit run src/app/streamlit_app.py

Two kinds of runs (sidebar):
  * AU-AIR reference runs (Stage A / Stage B): precomputed databases in data/runs/,
    made by scripts/run_auair.py on the laptop.
  * Uploaded runs (BUILD_SPEC_V3): data/uploads/<name>/ packages pushed by
    scripts/run_folder.py. They hold only the edge's raw facts; THIS app runs the cloud
    reasoning on them (src/cloud/reasoning.py: object IDs, movement, events, alerts).
It never runs YOLO and never needs the AU-AIR dataset, so it stays light enough for
Streamlit Community Cloud.
"""
from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:                     # make "import src...." work on Streamlit Cloud
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.agent import qa_agent  # noqa: E402
from src.agent.investigator import investigate  # noqa: E402
from src.agent.llm import LLM, set_llm  # noqa: E402
from src.agent.summary import fallback_summary  # noqa: E402
from src.cloud.db import CloudDB  # noqa: E402
from src.cloud.derived import get_derived  # noqa: E402
from src.cloud.formatting import display_name, event_line, split_object_id  # noqa: E402
from src.cloud.frame_index import get_frame_index, where_text  # noqa: E402
from src.cloud.pipeline import STAGE_LABELS, STAGES  # noqa: E402
from src.cloud.reasoning import run_cloud  # noqa: E402
from src.cloud.uploads import list_runs, load_run, manifest_hash, read_telemetry_records  # noqa: E402
from src.config import CACHE_DIR, RUNS_DIR, after_hours_text, get_auair_sessions, get_settings  # noqa: E402
from src.models import EVENT_TYPES  # noqa: E402

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛸", layout="wide")

SEV_ORDER = ["critical", "high", "medium", "low", "info"]
SEV_COLOURS = {"critical": "red", "high": "orange", "medium": "orange", "low": "blue", "info": "gray"}
CALC_STYLE = "background-color: rgba(70, 130, 220, 0.12); color: #1f4e8c"
PUBLIC_ROADS_NOTE = ("Real drone footage of public roads (AU-AIR). No property layout is assumed; movement is "
                     "described relative to the flight start point.")
CREDIT = ("Data: AU-AIR (Bozcan & Kayacan, ICRA 2020), CC BY-NC-SA. "
          "[Paper](https://arxiv.org/abs/2001.11737)")

st.markdown("""<style>
.block-container {padding-top: 1.4rem;}
.small {font-size: 0.86rem; color: rgba(120,120,120,1);}
.counts {font-size: 0.95rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data access (cached)
# ---------------------------------------------------------------------------

def available_runs() -> dict[str, dict[str, Path]]:
    """{session: {stage: db_path}} for the runs that exist."""
    out: dict[str, dict[str, Path]] = {}
    for sess_dir in sorted(RUNS_DIR.glob("*")) if RUNS_DIR.exists() else []:
        for stage, folder in STAGES.items():
            p = sess_dir / folder / "cloud.db"
            if p.exists():
                out.setdefault(sess_dir.name, {})[stage] = p
    return out


@st.cache_resource(show_spinner=False)
def open_db(path_str: str, mtime: float) -> CloudDB:
    return CloudDB(path_str)


@st.cache_resource(show_spinner=False)
def init_llm() -> LLM:
    llm = LLM(cache_dir=CACHE_DIR)
    set_llm(llm)
    return llm


@st.cache_resource(show_spinner="Reasoning on the uploaded run (object IDs, movement, events, alerts) ...")
def reason_uploaded(folder_str: str, package_hash: str) -> CloudDB:
    """The cloud side for an uploaded run: raw edge facts -> run database. Cached per package."""
    import tempfile
    s = get_settings()
    folder = Path(folder_str)
    run = load_run(folder, s)
    man = run.manifest
    cam = man.get("camera", {})
    names = [r.image_name for r in read_telemetry_records(folder / "telemetry.csv")]
    out = Path(tempfile.gettempdir()) / "drone_security_runs" / f"{folder.name}_{package_hash}"
    db = run_cloud(run.rows, run.telemetry, s, out_dir=out, hfov_deg=cam.get("hfov_deg"),
                   image_size=tuple(cam["image_size"]) if cam.get("image_size") else None,
                   edge_alarms=run.alarms, image_names=names, descriptions=run.descriptions,
                   meta={"source": "upload", "session": run.name, "stage": "U",
                         "stage_label": "uploaded run (YOLO on the laptop)", "manifest": man,
                         "thumbs_dir": str(folder / "thumbs"), "package_folder": str(folder)})
    db.set_meta("summary", {"text": fallback_summary(db), "mode": "offline mode"})
    db.commit()
    return db


@st.cache_data(show_spinner="The investigator is looking into this alert ...")
def ask_investigator(run_key: str, alert_id: int, _db: CloudDB) -> dict:
    """Investigator for one alert of an uploaded run, only when asked (protects the AI quota)."""
    alert = next(a for a in _db.alerts() if a.id == alert_id)
    return investigate(_db, alert, llm=init_llm())


@st.cache_data(show_spinner="Loading the run ...")
def load_tables(run_key: str, _db: CloudDB) -> dict:
    """Event log, alerts and sightings (with calculated columns) as data frames."""
    db = _db
    s = db.settings
    d = get_derived(db)
    first_desc = {}
    for x in db.get_meta("descriptions") or []:
        if x["text"] != "pending":
            first_desc.setdefault(x["object_id"], x["text"])
    ev_rows = []
    for e in d.events:
        typ, col, _ = split_object_id(e.object_id)
        det = e.details or {}
        ev_rows.append({"time": e.time, "object_id": e.object_id, "type": typ, "colour": col, "event": e.type,
                        "inferred": e.inferred, "distance_m": det.get("distance_m"),
                        "direction": det.get("direction"), "speed_kmh": det.get("speed_kmh"),
                        "duration_s": e.duration_s, "text": event_line(e, s),
                        "description": first_desc.get(e.object_id) if e.type == "APPEARED" else None})
    events = pd.DataFrame(ev_rows)
    al_rows = [{"id": a.id, "time": a.t, "severity": a.severity, "rule": a.rule_id, "object_id": a.object_id,
                "message": a.message, "reason": a.reason, "source": a.source,
                "recommendation": a.recommendation} for a in db.alerts()]
    alerts = pd.DataFrame(al_rows)
    point = {}
    for oid, res in d.motion.items():
        for p in res.points:
            point[(oid, p.t)] = p
    sg_rows = []
    for x in db.sightings():
        typ, col, _ = split_object_id(x.object_id)
        p = point.get((x.object_id, x.t))
        sg_rows.append({"object_id": x.object_id, "time": x.t, "x_m": round(x.x_m, 2), "y_m": round(x.y_m, 2),
                        "type": typ, "colour": col,
                        "distance_m": round(p.distance_m, 1) if p else None,
                        "speed_kmh": p.speed_kmh if p else None, "direction": p.direction if p else None,
                        "moving": (None if p is None or p.speed_mps is None else ("moving" if p.moving else "stopped"))})
    sightings = pd.DataFrame(sg_rows)
    return {"events": events, "alerts": alerts, "sightings": sightings}


def parse_rec(text) -> dict | None:
    if not isinstance(text, str) or not text:       # pandas gives NaN for "no recommendation"
        return None
    try:
        return json.loads(text)
    except ValueError:
        return {"assessment": text}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

runs = available_runs()
sessions_cfg = get_auair_sessions()
SOURCES = ["AU-AIR reference runs", "Uploaded runs"]

with st.sidebar:
    st.title("🛸 Drone Security Analyst")
    page = st.radio("Page", ["Data log", "Chatbot"], horizontal=True)
    source = st.radio("Runs", SOURCES, help="Reference runs: AU-AIR flights processed on the laptop (Stage A: "
                      "the dataset's labelled boxes; Stage B: YOLO). Uploaded runs: frames + telemetry processed "
                      "by scripts/run_folder.py on the laptop, pushed to GitHub, and reasoned on by this app.")
    if source == SOURCES[0]:
        if not runs:
            st.error("No reference runs in data/runs/.")
            st.stop()

        def sess_label(x: str) -> str:
            role = sessions_cfg.get(x, {}).get("role")
            return f"{x} ({role})" if role else x

        session = st.selectbox("Flight (AU-AIR session)", list(runs), format_func=sess_label)
        stage = st.radio("Stage", list(runs[session]), format_func=lambda x: STAGE_LABELS[x],
                         help="A: the dataset's hand-labelled boxes used as a perfect detector. "
                              "B: YOLO26-nano detections on the raw frames.")
        db_path = runs[session][stage]
        mtime = db_path.stat().st_mtime
        db = open_db(str(db_path), mtime)
        run_key, run_title, stem, upload = f"{db_path}:{mtime}", f"{session}, {STAGE_LABELS[stage]}", \
            f"{session}_{STAGES[stage]}", None
    else:
        if st.button("Check for new runs", width="stretch",
                     help="Reload the list (a run pushed from the laptop appears here 2-4 minutes later)."):
            st.cache_data.clear()
            reason_uploaded.clear()
            st.rerun()
        uploads = list_runs()
        if not uploads:
            st.info("No uploaded runs yet. Make one on the laptop with scripts/run_folder.py (see the README).")
            st.stop()

        def run_label(name: str) -> str:
            u = next(x for x in uploads if x["name"] == name)
            inp = u["manifest"].get("input", {})
            return f"{name}  ({u['created'][:16].replace('T', ' ')}, {inp.get('frame_count', '?')} frames)"

        name = st.selectbox("Uploaded run (newest first)", [u["name"] for u in uploads], format_func=run_label)
        upload = next(u for u in uploads if u["name"] == name)
        h = manifest_hash(upload["folder"])
        db = reason_uploaded(str(upload["folder"]), h)
        run_key, run_title, stem = f"upload:{name}:{h}", f"{name} (uploaded run)", name
    st.caption("Batch, not live: an uploaded run appears here a few minutes after the laptop pushes it.")
    st.info(PUBLIC_ROADS_NOTE)
    st.caption(CREDIT)

settings = get_settings()
derived = get_derived(db)
data_start, data_end = derived.track[0].time, derived.track[-1].time


# ---------------------------------------------------------------------------
# Page 1: Data log
# ---------------------------------------------------------------------------

def frame_lookup(events_df: pd.DataFrame) -> None:
    st.subheader("Frame lookup")
    fi = get_frame_index(db)
    quick = st.columns([1, 1, 1, 1])
    for col, typ in zip(quick, ("truck", "person", "car")):
        if col.button(f"Show all {typ} events", width="stretch"):
            st.session_state.lookup_type = typ
    typ = st.session_state.get("lookup_type")
    if typ:
        sub = events_df[events_df["type"] == typ] if not events_df.empty else events_df
        st.markdown(f"**All {typ} events ({len(sub)})** "
                    f"<span class='small'>(not limited by the filters above)</span>", unsafe_allow_html=True)
        if sub.empty:
            st.write(f"No {typ} events in this run.")
        else:
            st.dataframe(sub[["time", "object_id", "event", "text"]], hide_index=True, width="stretch",
                         height=min(400, 38 + 35 * len(sub)))
            shown = 0
            cols = st.columns(4)
            for t in sub["time"]:
                rec = fi.nearest_frame(t.to_pydatetime())
                if rec and rec.thumbnail and shown < 8:
                    cols[shown % 4].image(rec.thumbnail, caption=f"{rec.time:%H:%M:%S} frame {rec.frame_no}")
                    shown += 1
        if st.button("Hide"):
            st.session_state.lookup_type = None
            st.rerun()

    mode = st.radio("Look up by", ["Time", "Object"], horizontal=True, key="lookup_mode")
    if mode == "Time":
        t = st.slider("Time", min_value=data_start, max_value=data_end, value=data_start,
                      step=timedelta(seconds=1), format="HH:mm:ss", key="lookup_t")
        recs = fi.frames_by_time(t - timedelta(seconds=2), t + timedelta(seconds=2))
    else:
        oid = st.selectbox("Object", db.object_ids(), format_func=lambda o: f"{display_name(o, settings)} ({o})")
        recs = fi.frames_by_object(oid)
    if not recs:
        st.write("No frames there (a gap in the footage).")
        return
    table = pd.DataFrame([{"time": r.time, "frame": r.frame_no, "objects": ", ".join(o["object_id"] for o in r.objects),
                           "drone": where_text(r.drone_x_m, r.drone_y_m) if r.drone_x_m is not None else "",
                           "description": r.description} for r in recs])
    st.caption(f"{len(recs)} matching frame(s). Distances are from the flight start point.")
    st.dataframe(table, hide_index=True, width="stretch", height=min(300, 38 + 35 * len(table)))
    with_thumbs = [r for r in recs if r.thumbnail]
    if with_thumbs:
        cols = st.columns(4)
        step = max(1, len(with_thumbs) // 8)
        for k, r in enumerate(with_thumbs[::step][:8]):
            cols[k % 4].image(r.thumbnail, caption=f"{r.time:%H:%M:%S} frame {r.frame_no}")
    else:
        st.caption("No thumbnail was saved for these frames (thumbnails exist for frames with events or alerts, "
                   "and one every 5 seconds).")


def run_details(man: dict) -> None:
    """The uploaded run's manifest: proves where the input came from and how it was processed."""
    inp, det, edge, gem, camm = (man.get(k, {}) for k in ("input", "detector", "edge", "gemini", "camera"))
    with st.expander("Run details (from the laptop's manifest.json)"):
        st.markdown(
            f"- **Input:** `{inp.get('telemetry_file')}` + {inp.get('frame_count')} frames from "
            f"`{inp.get('frames_folder')}`, {inp.get('start', '')[:19].replace('T', ' ')} to "
            f"{inp.get('end', '')[11:19]} ({inp.get('duration_s')} s)\n"
            f"- **Telemetry:** altitude {inp.get('altitude_m')} m, {inp.get('frame_rate')} frames/s on average\n"
            f"- **Camera:** pitch {camm.get('pitch_deg')} deg ({camm.get('pitch_source')}), field of view "
            f"{camm.get('hfov_deg')} deg, frames {camm.get('image_size')}\n"
            f"- **Edge detector:** {det.get('model')} on {det.get('device')}, {edge.get('frames_per_s')} frames/s, "
            f"{edge.get('detections')} detections {edge.get('detections_by_type')}\n"
            f"- **Gemini (on the laptop):** {gem.get('status')}, {gem.get('calls', 0)} call(s), "
            f"model {', '.join(gem.get('models') or []) or '-'}\n"
            f"- **Run created:** {man.get('created', '').replace('T', ' ')} by app version `{man.get('app_version')}`")
        st.json(man, expanded=False)


def descriptions_section(evf: pd.DataFrame) -> None:
    desc = db.get_meta("descriptions") or []
    folder = Path(db.get_meta("package_folder") or ".")
    st.subheader("Object descriptions (Gemini)")
    st.caption("Written by Gemini on the laptop when the run was made, from a few keyframes (one line per "
               "detection). The cloud then linked each detection to its object ID. \"pending\" means Gemini's "
               "free daily quota ran out; retry on the laptop with run_folder.py --describe-only.")
    if not desc:
        st.write("No descriptions for this run.")
        return
    by_obj: dict[str, list] = {}
    for x in desc:
        by_obj.setdefault(x["object_id"], []).append(x)
    shown = set(evf["object_id"]) if not evf.empty else set(by_obj)
    with st.container(height=360):
        for oid, items in by_obj.items():
            if oid not in shown:
                continue
            c1, c2 = st.columns([1, 6])
            crop = folder / "crops" / f"{items[0]['row_id']}.jpg"
            if crop.exists():
                c1.image(str(crop), width=90)
            lines = [f"**{display_name(oid, settings)}** `{oid}`"]
            lines += [f"- {x['time'][11:19]}: " + ("_pending (quota)_" if x["text"] == "pending" else x["text"])
                      for x in items[:4]]
            c2.markdown("\n".join(lines))
    unplaced = db.get_meta("descriptions_unplaced") or 0
    if unplaced:
        st.caption(f"{unplaced} more description(s) belong to detections the cloud did not place on the ground "
                   "(cut off by the frame edge, too far, or implausibly large).")


def data_log_page() -> None:
    tables = load_tables(run_key, db)
    ev, al, sg = tables["events"], tables["alerts"], tables["sightings"]
    meta_report = db.get_meta("report") or {}
    summary = db.get_meta("summary")
    st.header(f"Data log: {run_title}")
    if summary:
        st.markdown(f"<div class='small'>{summary['text']} <i>({summary['mode']})</i></div>", unsafe_allow_html=True)
    if upload is not None:
        st.success(f"Reasoned by this dashboard (the cloud side) in {getattr(db, 'reason_seconds', 0):.1f} s from "
                   f"{db.get_meta('edge_rows'):,} edge rows uploaded by the laptop: object IDs, movement, events and "
                   "alerts were worked out here, not on the laptop.")
        run_details(upload["manifest"])

    # Filters
    f1, f2, f3, f4, f5 = st.columns([3, 1.3, 1.3, 1.6, 1.2])
    t0, t1 = f1.slider("Time range (real recording time)", min_value=data_start, max_value=data_end,
                       value=(data_start, data_end), step=timedelta(seconds=10), format="HH:mm:ss")
    types = sorted(sg["type"].unique()) if not sg.empty else []
    colours = sorted(sg["colour"].unique()) if not sg.empty else []
    sel_types = f2.multiselect("Object type", types)
    sel_cols = f3.multiselect("Colour", colours)
    sel_ev = f4.multiselect("Event type", list(EVENT_TYPES))
    moving = f5.selectbox("Moving / stopped", ["all", "moving", "stopped"])

    def keep(df: pd.DataFrame, time_col: str = "time") -> pd.Series:
        m = (df[time_col] >= pd.Timestamp(t0)) & (df[time_col] <= pd.Timestamp(t1))
        if sel_types and "type" in df:
            m &= df["type"].isin(sel_types)
        if sel_cols and "colour" in df:
            m &= df["colour"].isin(sel_cols)
        return m

    evf = ev[keep(ev)] if not ev.empty else ev
    if sel_ev and not evf.empty:
        evf = evf[evf["event"].isin(sel_ev)]
    if moving != "all" and not evf.empty:
        moving_events = {"moving": {"APPROACHING", "MOVING_AWAY"}, "stopped": {"STOPPED", "LOITER"}}[moving]
        evf = evf[evf["event"].isin(moving_events)]
    sgf = sg[keep(sg)] if not sg.empty else sg
    if moving != "all" and not sgf.empty:
        sgf = sgf[sgf["moving"] == moving]
    alf = al
    if not al.empty:
        alf = al[(al["time"] >= pd.Timestamp(t0)) & (al["time"] <= pd.Timestamp(t1))]
        if sel_types or sel_cols:
            ok = set(sgf["object_id"]) if not sgf.empty else set()
            alf = alf[alf["object_id"].isin(ok) | alf["object_id"].isna()]

    # 1. Counts row
    st.markdown(f"<div class='counts'>Frames processed <b>{meta_report.get('frames_processed', len(derived.track))}</b>"
                f" &nbsp;·&nbsp; objects logged <b>{sgf['object_id'].nunique() if not sgf.empty else 0}</b>"
                f" &nbsp;·&nbsp; events <b>{len(evf)}</b> &nbsp;·&nbsp; alerts <b>{len(alf)}</b>"
                f" <span class='small'>(for the filters)</span></div>", unsafe_allow_html=True)

    # 2. Event log
    st.subheader("Event log")
    st.caption("Newest first. Inferred events (in a gap) are marked \"(not observed directly)\".")
    with st.container(height=320):
        if evf.empty:
            st.write("No events for these filters.")
        else:
            lines = []
            for _, e in evf.sort_values("time", ascending=False).iterrows():
                d = e.get("description")
                lines.append(f"- {e['text']}" + (f" — _Gemini: {d}_" if isinstance(d, str) and d else ""))
            st.markdown("\n".join(lines))

    if upload is not None:
        descriptions_section(evf)

    # 3. Alerts
    st.subheader("Alerts")
    st.caption(f"After-hours alerts use a {after_hours_text(settings)}. High and critical alerts have the "
               "investigator's recommendation. \"Seen again\" compares object IDs, which are type + colour + a "
               "number: on a busy road a look-alike vehicle (another grey car) can get the same ID, so it often "
               "means \"a similar vehicle\", not the same one.")
    with st.container(height=360):
        if alf.empty:
            st.write("No alerts for these filters.")
        for _, a in alf.sort_values(["time", "id"], ascending=False).iterrows():
            colour = SEV_COLOURS.get(a["severity"], "gray")
            st.markdown(f"**{a['time']:%H:%M:%S}** :{colour}-badge[{a['severity']}] `{a['rule']}` {a['message']}  \n"
                        f"<span class='small'>Why: {a['reason']}</span>", unsafe_allow_html=True)
            rec = parse_rec(a["recommendation"])
            ikey = f"inv::{run_key}::{a['id']}"
            if rec is None and upload is not None and a["severity"] in ("high", "critical"):
                if ikey in st.session_state:
                    rec = st.session_state[ikey]
                elif st.button("Ask the investigator", key=ikey + "::btn",
                               help="Runs the alert investigator now (uses the AI quota only when clicked)."):
                    st.session_state[ikey] = ask_investigator(run_key, int(a["id"]), db)
                    st.rerun()
            if rec:
                with st.expander(f"Investigator's recommendation ({rec.get('mode', '')})"):
                    st.markdown(f"**Assessment:** {rec.get('assessment', '')}  \n"
                                f"**Risk:** {rec.get('risk', '?')}  \n"
                                f"**Recommended action:** {rec.get('recommended_action', '')}")
                    for e in rec.get("evidence", []):
                        st.markdown(f"- {e}")

    # 4. Sightings log
    st.subheader("Sightings log (raw stored data)")
    st.caption("object_id, time, x_m, y_m are stored in the database (metres east / north of the flight start "
               "point). The shaded columns are **calculated, not stored**.")
    calc_cols = ["type", "colour", "distance_m", "speed_kmh", "direction", "moving"]
    show = sgf.sort_values("time", ascending=False).head(5000)
    if show.empty:
        st.write("No sightings for these filters.")
    else:
        styled = show.style.map(lambda _: CALC_STYLE, subset=calc_cols).format(
            {"x_m": "{:.2f}", "y_m": "{:.2f}", "distance_m": "{:.1f}", "speed_kmh": "{:.0f}"}, na_rep="")
        st.dataframe(styled, hide_index=True, width="stretch", height=320,
                     column_config={c: st.column_config.Column(f"{c} (calculated)") for c in calc_cols})
        if len(sgf) > len(show):
            st.caption(f"Showing the newest 5,000 of {len(sgf):,} sightings; narrow the filters or download the CSV.")

    # 5. Frame lookup
    frame_lookup(ev)

    # 6. Downloads
    st.subheader("Download (current filters)")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Event log (CSV)", evf.to_csv(index=False), f"{stem}_events.csv", "text/csv",
                       width="stretch")
    d2.download_button("Alerts (CSV)", alf.to_csv(index=False), f"{stem}_alerts.csv", "text/csv",
                       width="stretch")
    d3.download_button("Sightings (CSV)", sgf.to_csv(index=False), f"{stem}_sightings.csv", "text/csv",
                       width="stretch")


# ---------------------------------------------------------------------------
# Page 2: Chatbot
# ---------------------------------------------------------------------------

def render_answer(msg: dict) -> None:
    st.markdown(msg["content"])
    if msg.get("note"):
        st.caption(msg["note"])
    with st.expander("How the agent got this"):
        st.caption(f"Answered in **{msg.get('mode', '?')}**. Tool calls, in order:")
        if not msg.get("tool_trace"):
            st.write("No tools were called.")
        for i, step in enumerate(msg.get("tool_trace", []), 1):
            args = ", ".join(f"{k}={v!r}" for k, v in step.get("args", {}).items())
            st.markdown(f"{i}. `{step['tool']}({args})` → {step.get('summary', '')}")


def chatbot_page() -> None:
    llm = init_llm()
    st.header(f"Chatbot: {run_title}")
    badge = ":green-badge[AI agent (Gemini)]" if llm.available else \
        ":gray-badge[offline mode: no Gemini key, answers come from fixed templates]"
    st.markdown(badge)
    st.caption("Answers come only from this flight's stored data, through read-only tools. "
               "Ask about objects, events, alerts, times or YOLO's accuracy.")
    key = f"chat::{run_key}"
    if key not in st.session_state:
        st.session_state[key] = []
    chat = st.session_state[key]
    st.markdown("**Suggested questions**")
    qs = qa_agent.suggested_questions(db)
    cols = st.columns(2)
    for i, q in enumerate(qs):
        if cols[i % 2].button(q, key=f"sq{i}", width="stretch"):
            st.session_state.pending_q = q
    typed = st.chat_input("Ask about this flight, e.g. 'Which vehicles came towards the start point?'")
    question = typed or st.session_state.pop("pending_q", None)
    for msg in chat:
        with st.chat_message(msg["role"]):
            render_answer(msg) if msg["role"] == "assistant" else st.markdown(msg["content"])
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        history = [{"role": m["role"], "content": m["content"]} for m in chat]
        with st.chat_message("assistant"):
            with st.spinner("Looking it up ..."):
                res = qa_agent.answer(question, db, history=history, llm=llm)
            msg = {"role": "assistant", "content": res["answer"], "tool_trace": res["tool_trace"],
                   "mode": res["mode"], "note": res.get("note")}
            render_answer(msg)
        chat += [{"role": "user", "content": question}, msg]
    if chat and st.button("Clear chat"):
        st.session_state[key] = []
        st.rerun()


if page == "Data log":
    data_log_page()
else:
    chatbot_page()
