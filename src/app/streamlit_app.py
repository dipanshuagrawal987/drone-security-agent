"""Drone Security Analyst - dashboard (Streamlit).

Run from the repository root:
    streamlit run src/app/streamlit_app.py

Data source, in order of preference:
  1. data/cloud.db       - your own local run of scripts/run_pipeline.py
  2. data/demo/cloud.db  - the prebuilt demo shipped with the repo (used when deployed)
  3. neither exists      - the pipeline is run once automatically (about 10 s)
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:                     # make "import src...." work on Streamlit Cloud
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.agent import qa_agent  # noqa: E402
from src.agent.llm import LLM, set_llm  # noqa: E402
from src.agent.summary import one_sentence_summary  # noqa: E402
from src.agent.tools import AgentTools  # noqa: E402
from src.cloud.db import CloudDB  # noqa: E402
from src.cloud.events import build_engine, derive_events, derive_logs  # noqa: E402
from src.cloud.formatting import display_name, event_line, split_object_id  # noqa: E402
from src.cloud.frame_index import get_frame_index  # noqa: E402
from src.cloud.zones import zone_label, zone_polygons  # noqa: E402
from src.config import DATA_DIR, DEMO_DIR, get_property_map  # noqa: E402
from src.cloud.camera import DroneState, camera_footprint  # noqa: E402

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛡️", layout="wide")

SEV_COLOURS = {"critical": "#d62728", "high": "#ff7f0e", "medium": "#e0a800", "low": "#1f77b4",
               "info": "#7f7f7f"}
SEV_ORDER = ["critical", "high", "medium", "low", "info"]
ZONE_FILL = {"outside": "#e9e9e9", "main_gate": "#ffe0b2", "driveway": "#f4efe1", "parking": "#dde9f7",
             "garage": "#e8def5", "back_yard": "#dff0d8", "restricted": "#f8d0d0"}
TYPE_COLOURS = {"car": "#1565c0", "truck": "#2e7d32", "van": "#6d4c41", "bike": "#00838f",
                "bus": "#5e35b1", "person": "#c62828"}
EXAMPLE_FRAMES = """Time 23:59, location: gate
Frame 1: person at gate
Time 00:00, location: gate
Frame 2: person at gate
Time 00:01, location: gate
Frame 3: person at gate
Frame 4: blue truck at gate"""

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.kpi {border: 1px solid rgba(128,128,128,.30); border-radius: 10px; padding: 12px 14px;
      background: rgba(128,128,128,.06);}
.kpi .v {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.kpi .l {font-size: 0.80rem; opacity: .70; text-transform: uppercase; letter-spacing: .04em;}
.kpi .s {font-size: 0.80rem; opacity: .70;}
.sev {display: inline-block; padding: 1px 8px; border-radius: 10px; color: white; font-size: .75rem;
      font-weight: 600; text-transform: uppercase; margin-right: 6px; min-width: 64px; text-align: center;}
.alertrow {padding: 6px 0; border-bottom: 1px solid rgba(128,128,128,.20);}
.summary {font-size: 1.12rem; background: rgba(31,119,180,.10); border-left: 4px solid #1f77b4; padding: 12px 16px;
          border-radius: 6px; margin-bottom: 8px;}
.badge {display:inline-block; padding: 2px 10px; border-radius: 12px; font-size: .75rem; font-weight:600;}
.badge-ai {background:#e3f2fd; color:#0d47a1;} .badge-off {background:#eceff1; color:#37474f;}
.muted {opacity:.70; font-size:.85rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

def _pick_db_path() -> Path:
    for p in (DATA_DIR / "cloud.db", DEMO_DIR / "cloud.db"):
        if p.exists():
            return p
    return DATA_DIR / "cloud.db"


@st.cache_resource(show_spinner=False)
def open_db(path_str: str, mtime: float) -> CloudDB:
    return CloudDB(path_str)


def ensure_data() -> CloudDB:
    path = _pick_db_path()
    if not path.exists():
        with st.spinner("First start: simulating the night and running the pipeline (about 10 s)..."):
            from src.agent.investigator import run_investigations
            from src.cloud.pipeline import run_scenario_pipeline
            from src.sim.render import ensure_scenario
            folder = ensure_scenario("night_demo")
            db, _ = run_scenario_pipeline(folder, db_path=path,
                                          track_path=DATA_DIR / "night_demo" / "drone_track.json",
                                          alarm_path=DATA_DIR / "edge_alarms.jsonl")
            run_investigations(db)
            one_sentence_summary(db, refresh=True)
            db.close()
    return open_db(str(path), path.stat().st_mtime)


@st.cache_resource(show_spinner=False)
def init_llm(cache_dir: str) -> LLM:
    llm = LLM(cache_dir=Path(cache_dir))
    set_llm(llm)
    return llm


db = ensure_data()
DB_KEY = (str(db.path), db.path.stat().st_mtime)
LLM_CLIENT = init_llm(str(DEMO_DIR / "cache" if "demo" in str(db.path) else DATA_DIR / "cache"))
SETTINGS = db.settings


@st.cache_data(show_spinner=False)
def load_sightings(_key) -> pd.DataFrame:
    rows = db.query("SELECT object_id, t, x_m, y_m FROM sightings ORDER BY t")
    df = pd.DataFrame(rows, columns=["object_id", "t", "x", "y"])
    df["t"] = pd.to_datetime(df["t"])
    df["type"] = df["object_id"].str.split("-").str[0]
    return df


@st.cache_data(show_spinner=False)
def load_track(_key) -> pd.DataFrame:
    rel = db.get_meta("drone_track_path")
    p = Path(rel) if rel else None
    if p is not None and not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    if p is None or not p.exists():
        return pd.DataFrame(columns=["frame_no", "time", "x", "y", "heading", "state", "zone"])
    d = json.loads(p.read_text(encoding="utf-8"))
    df = pd.DataFrame(d["rows"], columns=d["columns"])
    df["time"] = pd.to_datetime(df["time"])
    return df


@st.cache_data(show_spinner=False)
def load_alerts(_key) -> pd.DataFrame:
    rows = [a.model_dump() for a in db.alerts()]
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_events(_key) -> list[dict]:
    return [e.model_dump() | {"text": event_line(e, SETTINGS)} for e in derive_events(db)]


@st.cache_data(show_spinner=False)
def load_logs(_key) -> pd.DataFrame:
    rows = [entry.model_dump() for entry in derive_logs(db)]
    return pd.DataFrame(rows)


def data_range() -> tuple[datetime, datetime]:
    return (datetime.fromisoformat(db.get_meta("data_start")),
            datetime.fromisoformat(db.get_meta("data_end")))


def sev_badge(sev: str) -> str:
    return f"<span class='sev' style='background:{SEV_COLOURS.get(sev, '#999')}'>{sev}</span>"


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(f"<div class='kpi'><div class='l'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def parse_rec(text: str | None) -> dict | None:
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return {"assessment": text}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🛡️ Drone Security Analyst")
    st.caption("Edge senses · cloud reasons · AI explains")
    src_label = "prebuilt demo" if "demo" in str(db.path) else "local pipeline run"
    st.markdown(f"**Data:** {db.get_meta('scenario')} ({src_label})")
    start_t, end_t = data_range()
    st.markdown(f"**Night:** {start_t:%d %b %H:%M} → {end_t:%d %b %H:%M}")
    if LLM_CLIENT.available:
        st.markdown("<span class='badge badge-ai'>AI agent: Gemini key found</span>", unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge badge-off'>Offline mode: no Gemini key</span>", unsafe_allow_html=True)
        st.caption("The Q&A still works with the built-in offline router. Add GEMINI_API_KEY to "
                   "Streamlit secrets to enable the AI agent.")
    st.divider()
    st.caption("Video is simulated (text descriptions + simulated detector output), as allowed by the brief. "
               "Rules are deterministic code; AI is used only for Q&A, alert investigation and the summary.")

tabs = st.tabs(["Overview", "Live map replay", "Logs", "Alerts", "Frame index", "Ask the agent",
                "Try your own frames", "Scale & design"])


# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------

with tabs[0]:
    summary = db.get_meta("summary") or one_sentence_summary(db)
    mode_badge = "badge-ai" if summary.get("mode") == "AI agent" else "badge-off"
    st.markdown(f"<div class='summary'>{summary['text']}</div>"
                f"<span class='badge {mode_badge}'>summary: {summary.get('mode', 'offline mode')}</span>",
                unsafe_allow_html=True)
    st.write("")
    ov = AgentTools(db).scenario_overview()
    events = load_events(DB_KEY)
    alerts_df = load_alerts(DB_KEY)
    n_in = sum(e["type"] == "IN" for e in events)
    n_out = sum(e["type"] == "OUT" for e in events)
    n_inf = sum(e["inferred"] for e in events)
    c = st.columns(5)
    kpi(c[0], "Objects seen", str(ov["total_count"]), "unique object IDs")
    kpi(c[1], "IN / OUT events", f"{n_in} / {n_out}", f"{n_inf} inferred (not seen directly)")
    sev_txt = " ".join(f"<span style='color:{SEV_COLOURS[s]};font-weight:600'>{n} {s}</span>"
                       for s, n in ov["alerts_by_severity"].items())
    kpi(c[2], "Alerts", str(len(alerts_df)), sev_txt)
    kpi(c[3], "Main gate watched", f"{ov['main_gate_watched_percent']:.0f}%", "of the night")
    kpi(c[4], "Max upload delay", f"{(ov['max_upload_delay_s'] or 0) / 60:.0f} min",
        "edge queued data during outage")

    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Night at a glance")
        sdf = load_sightings(DB_KEY)
        fig = go.Figure()
        names = []
        for oid, g in sdf.groupby("object_id", sort=False):
            ts = g["t"].sort_values().tolist()
            visits, s0, prev = [], ts[0], ts[0]
            for t in ts[1:]:
                if (t - prev).total_seconds() > 900:
                    visits.append((s0, prev))
                    s0 = t
                prev = t
            visits.append((s0, prev))
            name = f"{display_name(oid, SETTINGS)} ({oid})"
            names.append(name)
            colour = TYPE_COLOURS.get(oid.split("-")[0], "#555")
            for a, b in visits:
                b2 = max(b, a + timedelta(minutes=2))
                fig.add_trace(go.Scatter(x=[a, b2], y=[name, name], mode="lines",
                                         line=dict(color=colour, width=12), showlegend=False,
                                         hovertemplate=f"{name}<br>%{{x|%H:%M}}<extra></extra>"))
        cov = build_engine(db).coverage
        for iv in cov.intervals:
            if iv.state == "docked":
                fig.add_vrect(x0=iv.start_t, x1=iv.end_t, fillcolor="#9e9e9e", opacity=0.18, line_width=0,
                              annotation_text="drone docked", annotation_position="top left")
        if len(alerts_df):
            for sev in SEV_ORDER:
                sub = alerts_df[alerts_df["severity"] == sev]
                if len(sub):
                    fig.add_trace(go.Scatter(x=sub["t"], y=["⚠ Alerts"] * len(sub), mode="markers",
                                             marker=dict(size=13, color=SEV_COLOURS[sev], symbol="diamond"),
                                             name=sev, text=sub["message"],
                                             hovertemplate="%{text}<extra></extra>"))
        # Pin the time axis to the night itself so it never stretches to a whole day.
        trk = load_track(DB_KEY)
        times = list(sdf["t"]) + (list(trk["time"]) if len(trk) else [])
        x_range = [min(times) - timedelta(minutes=5), max(times) + timedelta(minutes=5)] if times else None
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10),
                          yaxis=dict(categoryorder="array", categoryarray=["⚠ Alerts"] + names[::-1]),
                          xaxis=dict(tickformat="%H:%M", range=x_range), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Latest alerts")
        if len(alerts_df):
            latest = alerts_df.sort_values("t", ascending=False).head(5)
            html = "".join(f"<div class='alertrow'>{sev_badge(r.severity)} {r.message} "
                           f"<span class='muted'>({r.rule_id}, {r.source})</span></div>"
                           for r in latest.itertuples())
            st.markdown(html, unsafe_allow_html=True)
        else:
            st.info("No alerts.")
        st.subheader("Entries and exits")
        for e in [e for e in events if e["type"] in ("IN", "OUT")][-8:]:
            st.markdown(("⚠️ " if e["inferred"] else "• ") + e["text"])


# ---------------------------------------------------------------------------
# 2. Live map replay
# ---------------------------------------------------------------------------

def map_figure(t: datetime, sdf: pd.DataFrame, track: pd.DataFrame) -> tuple[go.Figure, dict | None]:
    fig = go.Figure()
    pm = get_property_map()
    for zid, poly in zone_polygons():
        xs, ys = poly.exterior.xy
        fig.add_trace(go.Scatter(x=list(xs), y=list(ys), fill="toself", mode="lines",
                                 fillcolor=ZONE_FILL.get(zid, "#eee"), line=dict(color="#90a4ae", width=1),
                                 hoverinfo="skip", showlegend=False))
        c = poly.representative_point()
        fig.add_annotation(x=c.x, y=c.y + (8 if zid in ("parking", "driveway") else 0),
                           text=zone_label(zid), showarrow=False,
                           font=dict(size=11, color="#455a64"))
    drone = None
    if len(track):
        idx = track["time"].searchsorted(pd.Timestamp(t), side="right") - 1
        if idx >= 0:
            drone = track.iloc[idx].to_dict()
            state = {0: "hovering", 1: "flying", 2: "docked"}.get(int(drone["state"]), "?")
            drone["state_name"] = state
            if state != "docked":
                ds = DroneState(drone["x"], drone["y"], SETTINGS["drone"]["altitude_m"], drone["heading"],
                                SETTINGS["drone"]["pitch_deg"])
                fp = camera_footprint(ds)
                b = pm["map_bounds"]
                from shapely.geometry import box
                fp = fp.intersection(box(b["x_min"] - 5, b["y_min"] - 5, b["x_max"] + 5, b["y_max"] + 20))
                if not fp.is_empty and fp.geom_type == "Polygon":
                    fx, fy = fp.exterior.xy
                    fig.add_trace(go.Scatter(x=list(fx), y=list(fy), fill="toself", mode="lines",
                                             fillcolor="rgba(33,150,243,0.13)",
                                             line=dict(color="rgba(33,150,243,0.6)", dash="dot"),
                                             name="camera view", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[drone["x"]], y=[drone["y"]], mode="markers+text",
                                     marker=dict(symbol="triangle-up", size=18, color="#0d47a1",
                                                 angle=float(drone["heading"])),
                                     text=[f"drone ({state})"], textposition="top center",
                                     name="drone", hoverinfo="skip"))
    # Objects: recent sightings, trails, fading "last seen" markers.
    recent = sdf[(sdf["t"] <= t) & (sdf["t"] >= t - timedelta(minutes=15))]
    for oid, g in recent.groupby("object_id"):
        last = g.iloc[-1]
        age = (t - last["t"]).total_seconds()
        typ = oid.split("-")[0]
        colour = TYPE_COLOURS.get(typ, "#555")
        trail = g[g["t"] >= t - timedelta(seconds=120)]
        if len(trail) > 1:
            fig.add_trace(go.Scatter(x=trail["x"], y=trail["y"], mode="lines", showlegend=False,
                                     line=dict(color=colour, width=2), opacity=0.5, hoverinfo="skip"))
        live = age <= 5
        label = oid if live else f"{oid} ({age / 60:.0f} min ago)"
        fig.add_trace(go.Scatter(
            x=[last["x"]], y=[last["y"]], mode="markers+text", showlegend=False,
            marker=dict(size=14 if live else 10, color=colour, opacity=1.0 if live else 0.35,
                        symbol="circle" if typ == "person" else "square",
                        line=dict(color="white", width=1)),
            text=[label], textposition="bottom center", textfont=dict(size=10),
            hovertemplate=f"{display_name(oid, SETTINGS)}<br>{oid}<br>last seen %{{customdata}}<extra></extra>",
            customdata=[last["t"].strftime("%H:%M:%S")]))
    b = pm["map_bounds"]
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.02, x=0),
                      xaxis=dict(range=[b["x_min"] - 3, b["x_max"] + 3], showgrid=False, zeroline=False,
                                 title="metres east of gate"),
                      yaxis=dict(range=[b["y_min"] - 3, b["y_max"] + 15], showgrid=False, zeroline=False,
                                 scaleanchor="x", scaleratio=1, title="metres north"))
    return fig, drone


with tabs[1]:
    sdf = load_sightings(DB_KEY)
    track = load_track(DB_KEY)
    start_t, end_t = data_range()
    if "replay_t" not in st.session_state:
        # Start the replay at midnight (the busiest part of the demo night) if the data covers it.
        midnight = datetime.combine(start_t.date() + timedelta(days=1), datetime.min.time())
        st.session_state.replay_t = midnight if start_t <= midnight <= end_t else start_t
    events = load_events(DB_KEY)
    alerts_df = load_alerts(DB_KEY)
    moments = {"(jump to a key moment)": None}
    for e in events:
        if e["type"] == "IN":
            moments[f"{e['time']:%H:%M} · {e['text']}"] = e["time"] - timedelta(seconds=20)
    for r in alerts_df.itertuples():
        moments[f"{r.t:%H:%M} · ALERT {r.message}"] = r.t
    ctl = st.columns([2, 1, 1, 1])
    jump = ctl[0].selectbox("Key moments", list(moments), key="jump")
    if moments.get(jump) and st.session_state.get("_last_jump") != jump:
        st.session_state.replay_t = moments[jump].replace(microsecond=0)
        st.session_state._last_jump = jump
    step_label = ctl[1].selectbox("Step", ["10 s", "60 s", "5 min"], index=0)
    step = {"10 s": 10, "60 s": 60, "5 min": 300}[step_label]
    playing = ctl[2].toggle("▶ Play", key="playing")
    if ctl[3].button("Step forward ⏭"):
        st.session_state.replay_t = min(end_t, st.session_state.replay_t + timedelta(seconds=step))

    @st.fragment(run_every=1.0 if playing else None)
    def replay_view():
        if st.session_state.get("playing"):
            nxt = st.session_state.replay_t + timedelta(seconds=step)
            st.session_state.replay_t = min(end_t, nxt)
        t = st.slider("Time", min_value=start_t, max_value=end_t, step=timedelta(seconds=10),
                      format="HH:mm:ss", key="replay_t")
        mcol, scol = st.columns([3, 2])
        fig, drone = map_figure(t, sdf, track)
        mcol.plotly_chart(fig, width="stretch", key="replay_map")
        with scol:
            st.markdown(f"#### {t:%H:%M:%S}")
            rec = get_frame_index(db).frame_at(t=t)
            if drone and drone.get("state_name") == "docked":
                st.warning("Drone is docked (recharging). Nothing is being watched.")
            elif rec:
                st.markdown(f"**Frame description**  \n{rec.description}")
            win = alerts_df[(alerts_df["t"] <= t) & (alerts_df["t"] >= t - timedelta(minutes=15))] \
                if len(alerts_df) else alerts_df
            st.markdown("**Alerts in the last 15 min**")
            if len(win):
                st.markdown("".join(f"<div class='alertrow'>{sev_badge(r.severity)} {r.message}</div>"
                                    for r in win.itertuples()), unsafe_allow_html=True)
            else:
                st.caption("none")
            st.markdown("**Legend**: ■ vehicle  ● person · faded = last seen earlier · dotted = camera view")

    replay_view()


# ---------------------------------------------------------------------------
# 3. Logs
# ---------------------------------------------------------------------------

with tabs[2]:
    st.subheader("Event log")
    st.caption("Every line is computed from sightings + the property map. ⚠ = inferred (happened while the "
               "drone was not watching; a time window is given instead of an exact time).")
    logs = load_logs(DB_KEY)
    if logs.empty:
        st.info("No log entries.")
    else:
        f = st.columns(5)
        types = f[0].multiselect("Object type", sorted(logs["object_type"].unique()))
        colours = f[1].multiselect("Colour", sorted(logs["colour"].unique()))
        zones = f[2].multiselect("Zone", sorted(logs["zone"].unique()), format_func=zone_label)
        kinds = f[3].multiselect("Event type", ["SPOTTED", "IN", "OUT", "PARKED", "LOITER"],
                                 default=["IN", "OUT", "PARKED", "LOITER"])
        start_t, end_t = data_range()
        rng = f[4].slider("Time range", min_value=start_t, max_value=end_t, value=(start_t, end_t),
                          step=timedelta(minutes=5), format="HH:mm")
        sel = logs
        if types:
            sel = sel[sel["object_type"].isin(types)]
        if colours:
            sel = sel[sel["colour"].isin(colours)]
        if zones:
            sel = sel[sel["zone"].isin(zones)]
        if kinds:
            sel = sel[sel["kind"].isin(kinds)]
        sel = sel[(sel["time"] >= rng[0]) & (sel["time"] <= rng[1] + timedelta(minutes=5))]
        view = pd.DataFrame({
            "Time": sel["time"].dt.strftime("%H:%M:%S"),
            "Log": [("⚠ " if inf else "") + txt for inf, txt in zip(sel["inferred"], sel["text"])],
            "Type": sel["kind"], "Object": sel["object_id"], "Zone": sel["zone"].map(zone_label)})
        st.caption(f"{len(view)} of {len(logs)} lines")
        st.dataframe(view, width="stretch", hide_index=True, height=520)


# ---------------------------------------------------------------------------
# 4. Alerts
# ---------------------------------------------------------------------------

with tabs[3]:
    st.subheader("Alerts")
    st.caption("Raised by deterministic rules (cloud) or by the edge's offline backup rule. "
               "High and critical alerts were reviewed by the alert investigator agent.")
    alerts = db.alerts()
    if not alerts:
        st.info("No alerts.")
    else:
        sev_filter = st.multiselect("Severity", SEV_ORDER, default=SEV_ORDER)
        table = pd.DataFrame([{"Severity": a.severity, "Time": a.t.strftime("%H:%M:%S"),
                               "Message": a.message, "Reason": a.reason, "Source": a.source,
                               "Rule": a.rule_id} for a in alerts if a.severity in sev_filter])
        if len(table):
            styled = table.style.map(lambda v: f"background-color:{SEV_COLOURS.get(v, '')};color:white;"
                                               f"font-weight:600" if v in SEV_COLOURS else "",
                                     subset=["Severity"])
            st.dataframe(styled, width="stretch", hide_index=True)
        st.markdown("#### Investigator findings")
        for a in alerts:
            if a.severity not in sev_filter:
                continue
            rec = parse_rec(a.recommendation)
            title = f"{a.severity.upper()} · {a.t:%H:%M} · {a.message}"
            with st.expander(title, expanded=False):
                st.markdown(f"{sev_badge(a.severity)} **Rule** `{a.rule_id}` · source **{a.source}**",
                            unsafe_allow_html=True)
                st.markdown(f"**Why it fired:** {a.reason}")
                if rec:
                    risk = rec.get("risk", "?")
                    st.markdown(f"**Assessment:** {rec.get('assessment', '')}")
                    st.markdown(f"**Risk:** {risk}  ·  **Recommended action:** {rec.get('recommended_action', '')}")
                    if rec.get("evidence"):
                        st.markdown("**Evidence:**\n" + "\n".join(f"- {e}" for e in rec["evidence"]))
                    st.caption(f"Investigator mode: {rec.get('mode', '?')}")
                else:
                    st.caption("Not investigated (only high and critical alerts are, to keep AI cost low).")


# ---------------------------------------------------------------------------
# 5. Frame index
# ---------------------------------------------------------------------------

with tabs[4]:
    st.subheader("Frame index")
    st.caption("Every processed frame, queryable by time or by object. Built on demand from sightings, "
               "the drone track and coverage (not stored as a table).")
    fi = get_frame_index(db)
    start_t, end_t = data_range()
    qcol = st.columns([1, 2, 1])
    if qcol[0].button("Show all truck events", type="primary"):
        st.session_state.fi_mode = "By object / type"
        st.session_state.fi_query = "truck"
    mode = qcol[1].radio("Query by", ["By time range", "By object / type"], horizontal=True, key="fi_mode")
    if mode == "By time range":
        c1, c2 = st.columns(2)
        a = c1.time_input("From", value=datetime(2026, 12, 10, 23, 58).time(), step=60)
        b = c2.time_input("To", value=datetime(2026, 12, 11, 0, 2).time(), step=60)
        tools = AgentTools(db)
        s_t, e_t = tools.parse_time(a.strftime("%H:%M")), tools.parse_time(b.strftime("%H:%M"), True)
        recs = fi.frames_by_time(s_t, e_t)
        st.caption(f"{len(recs)} frames between {s_t:%H:%M} and {e_t:%H:%M}"
                   + (" (drone docked or no frames in this range)" if not recs else ""))
    else:
        options = ["truck", "car", "person", "van"] + db.object_ids()
        q = st.selectbox("Object, type or colour", options, key="fi_query")
        recs = fi.frames_by_object(q)
        evs = [e for e in load_events(DB_KEY) if e["object_id"].split("-")[0] == q
               or e["object_id"] == q or e["object_id"].startswith(q + "-")]
        st.markdown(f"**{q} events** ({len(evs)})")
        st.markdown("\n".join(f"- {'⚠ ' if e['inferred'] else ''}{e['text']}" for e in evs) or "_none_")
        st.caption(f"{len(recs)} frames contain '{q}'")
    shown = recs[:2000]
    st.dataframe(pd.DataFrame([{"Frame": r.frame_no, "Time": r.time.strftime("%H:%M:%S"),
                                "Drone zone": zone_label(r.drone_zone) if r.drone_zone else "",
                                "Objects": ", ".join(o["object_id"] for o in r.objects),
                                "Description": r.description} for r in shown]),
                 width="stretch", hide_index=True, height=440)
    if len(recs) > len(shown):
        st.caption(f"Showing first {len(shown)} of {len(recs)}.")


# ---------------------------------------------------------------------------
# 6. Ask the agent
# ---------------------------------------------------------------------------

def render_answer(msg: dict) -> None:
    badge = "badge-ai" if msg.get("mode") == "AI agent" else "badge-off"
    st.markdown(msg["content"])
    st.markdown(f"<span class='badge {badge}'>{msg.get('mode', '')}</span>", unsafe_allow_html=True)
    if msg.get("note"):
        st.caption(msg["note"])
    with st.expander("How the agent got this"):
        if not msg.get("trace"):
            st.caption("No tools were called.")
        for i, step in enumerate(msg.get("trace", []), 1):
            args = ", ".join(f"{k}={v!r}" for k, v in step["args"].items()) or "no arguments"
            st.markdown(f"{i}. `{step['tool']}({args})` → {step['summary']}")


with tabs[5]:
    st.subheader("Ask the agent")
    st.caption("Answers come only from tool results over the recorded data. Each answer shows the tool calls "
               "it made. Without a Gemini key, a built-in offline router answers the common questions.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    chips = st.columns(3)
    for i, q in enumerate(qa_agent.SUGGESTED_QUESTIONS):
        if chips[i % 3].button(q, key=f"chip{i}", width="stretch"):
            st.session_state.pending_q = q
    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
    # The conversation is drawn in this box, which sits ABOVE the input field, so new
    # questions and answers always appear above the place where you type.
    chat_box = st.container()
    typed = st.chat_input("Ask about the night, e.g. 'What happened between 23:50 and 00:15?'")
    question = typed or st.session_state.pop("pending_q", None)
    with chat_box:
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    render_answer(msg)
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
            with st.chat_message("assistant"):
                with st.spinner("Looking it up..."):
                    out = qa_agent.answer(question, db, history=history, llm=LLM_CLIENT)
                msg = {"role": "assistant", "content": out["answer"], "trace": out["tool_trace"],
                       "mode": out["mode"], "note": out.get("note")}
                render_answer(msg)
            st.session_state.chat += [{"role": "user", "content": question}, msg]


# ---------------------------------------------------------------------------
# 7. Try your own frames
# ---------------------------------------------------------------------------

with tabs[6]:
    st.subheader("Try your own frames")
    st.caption("Type frames in the assignment's format. They go through the real edge text parser and the "
               "cloud pipeline, in a separate temporary database (the demo data is never touched).")
    with st.expander("Format help"):
        st.markdown("""
- `Time 23:58, location: gate` sets the clock and where the drone is looking (until the next Time line)
- `Frame 1: blue truck at gate` – one object; several: `Frame 2: person near main gate, white car in parking`
- Frame lines without a new Time line are spaced by the interval below
- Types: car, truck, van, bike, bus, person · colours: white, black, grey, red, blue, green, yellow, dark, light
- Places: gate, main gate, driveway, parking, garage, back yard, warehouse / storage, road""")
    if st.button("Load example (midnight loitering)"):
        st.session_state.typed = EXAMPLE_FRAMES
    text = st.text_area("Frames", key="typed", height=200,
                        placeholder="Time 00:01, location: gate\nFrame 1: blue truck at gate")
    interval = st.number_input("Seconds between frames (when no new Time line)", 1, 600, 1)
    if st.button("Run", type="primary"):
        from src.cloud.pipeline import run_text_pipeline
        tmp = DATA_DIR / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        old = st.session_state.get("typed_db")
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        path = tmp / f"typed_{uuid.uuid4().hex[:8]}.db"
        tdb, rep, warns = run_text_pipeline(text or "", path, frame_interval_s=float(interval))
        st.session_state.typed_db = tdb
        st.session_state.typed_warn = warns
    tdb = st.session_state.get("typed_db")
    if tdb is not None:
        for w in st.session_state.get("typed_warn", []):
            st.warning(w)
        logs = derive_logs(tdb)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Logs**")
            if logs:
                st.markdown("\n".join(f"- {'⚠ ' if entry.inferred else ''}{entry.text}" for entry in logs))
            else:
                st.caption("No objects logged. (Time lines alone only set the clock and drone location.)")
        with c2:
            st.markdown("**Alerts**")
            al = tdb.alerts()
            if al:
                st.markdown("".join(f"<div class='alertrow'>{sev_badge(a.severity)} {a.message}<br>"
                                    f"<span class='muted'>{a.reason}</span></div>" for a in al),
                            unsafe_allow_html=True)
            else:
                st.caption("No alerts.")
        recs = get_frame_index(tdb).frames_by_time()
        if recs:
            st.markdown("**Frame index**")
            st.dataframe(pd.DataFrame([{"Frame": r.frame_no, "Time": r.time.strftime("%Y-%m-%d %H:%M:%S"),
                                        "Description": r.description} for r in recs]),
                         width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 8. Scale & design
# ---------------------------------------------------------------------------

with tabs[7]:
    st.subheader("Scale & design")
    bench = None
    for p in (DATA_DIR / "benchmark.json", DEMO_DIR / "benchmark.json"):
        if p.exists():
            bench = json.loads(p.read_text(encoding="utf-8"))
            break
    if bench:
        e, c, est = bench["edge"], bench["cloud"], bench["estimates"]
        st.markdown(f"Benchmark run on {bench['machine']} · {bench['when']}")
        k = st.columns(4)
        kpi(k[0], "Edge throughput", f"{e['frames_per_s']:,.0f} fps", f"{e['detections_per_s']:,.0f} detections/s")
        kpi(k[1], "Edge loop RAM", f"{e['peak_rss_mb']:.0f} MB", f"+{e['rss_increase_mb']:.0f} MB over baseline")
        kpi(k[2], "Cloud ingest", f"{c['rows_per_s']:,.0f} rows/s", f"events derived in {c['derive_events_s']:.2f} s")
        kpi(k[3], "Cloud peak RAM", f"{c['peak_rss_mb']:.0f} MB", f"DB {c['db_size_mb']:.1f} MB for one night")
        st.write("")
        st.markdown("#### Real deployment estimate (5 fps, 24 h)")
        st.dataframe(pd.DataFrame([
            {"Quantity": "Frames per day", "Value": f"{est['frames_per_day']:,}"},
            {"Quantity": "Sighting rows per day", "Value": f"{est['rows_per_day']:,}"},
            {"Quantity": "Database growth per day", "Value": f"{est['db_mb_per_day']:.0f} MB"},
            {"Quantity": "Rows per object per hour in view", "Value": f"{est['rows_per_object_hour']:,}"},
            {"Quantity": "AI calls per day (investigator + Q&A)", "Value": f"~{est['ai_calls_per_day']}"},
            {"Quantity": "AI calls per frame", "Value": "0 (rules are plain code)"},
        ]), hide_index=True, width="stretch")
    else:
        st.info("Run `python scripts/benchmark.py` to fill this section.")
    imgs = sorted((ROOT / "assets").glob("*.png")) + sorted((ROOT / "assets").glob("*.jpg"))
    if imgs:
        st.markdown("#### Architecture")
        for img in imgs:
            st.image(str(img), caption=img.stem.replace("_", " "), width="stretch")
    st.markdown("#### How it is built")
    st.markdown("""
- **Edge (drone dock, low compute):** only senses – detector output, colour bucket (or *unknown*), telemetry.
  One offline backup rule (restricted zone at night) works without internet. Uploads queue during outages.
- **Cloud:** camera geometry turns pixels into map positions → object IDs (type + colour) → events with
  hysteresis (IN / OUT / PARKED / LOITER, observed or *inferred*) → deterministic alert rules → SQLite.
- **AI:** Gemini is used only for the Q&A agent, the alert investigator (high/critical only) and the one-line
  summary. Never per frame. Responses are cached; everything has an offline fallback.""")
    st.markdown("#### Known limits")
    st.markdown("""
- Two identical-looking vehicles visiting at **different** times share one ID (identity = type + colour).
- Events that happen inside a coverage gap are only **inferred**, with a time window, never an exact time.
- Ground positions assume **flat ground** and accurate telemetry; hills or GPS error shift positions.
- The video is **simulated** (text + simulated detector output); real-video mode is optional and offline.
- Colour at night is less reliable; low-confidence colours become *unknown* (a separate ID) rather than a guess.""")
