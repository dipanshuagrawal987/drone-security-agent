"""Shared data models.

Every record that travels between modules (edge -> uploader -> cloud ->
agents -> dashboard) is one of these pydantic models. Having them in one file
means each module agrees on field names and types, and bad data fails loudly
instead of silently producing wrong alerts.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

# Object types the detector can output (AU-AIR / COCO classes are mapped onto these).
OBJECT_TYPES = ("car", "truck", "van", "bike", "bus", "person")
VEHICLE_TYPES = ("car", "truck", "van", "bike", "bus")
SEVERITIES = ("info", "low", "medium", "high", "critical")


# ---------------------------------------------------------------------------
# Edge side: what the drone sees
# ---------------------------------------------------------------------------

class Box(BaseModel):
    """Bounding box in pixels. (x, y) is the TOP-LEFT corner."""
    x: float
    y: float
    w: float
    h: float

    def bottom_centre(self) -> tuple[float, float]:
        """The point where the object touches the ground (used for geometry)."""
        return (self.x + self.w / 2.0, self.y + self.h)


class Detection(BaseModel):
    """One object found in one frame (ground-truth box in Stage A, YOLO in Stage B)."""
    type: str
    colour: str = "unknown"
    confidence: float = 1.0          # detector confidence
    colour_confidence: float = 1.0   # how sure the colour estimate is
    box: Optional[Box] = None        # camera mode


class Telemetry(BaseModel):
    """Drone state at one moment, as reported by the flight controller.

    heading_deg is the compass heading (0 = north, clockwise). pitch_deg is the
    CAMERA pitch below the horizon (AU-AIR does not record it, so it comes from
    a per-session setting). body_roll_deg / body_pitch_deg are the tilt of the
    drone body itself, which is a different thing.
    """
    time: datetime
    lat: float
    lon: float
    altitude_m: float
    heading_deg: float
    pitch_deg: float
    location_label: Optional[str] = None
    state: Literal["hovering", "flying", "docked"] = "hovering"
    body_roll_deg: Optional[float] = None
    body_pitch_deg: Optional[float] = None
    speed_mps: Optional[float] = None            # horizontal speed over ground
    vertical_speed_mps: Optional[float] = None   # positive = climbing


class UploadRow(BaseModel):
    """The only per-object record the edge sends to the cloud (spec 7.4)."""
    row_id: str
    time: datetime
    frame_no: int
    object_type: str
    colour: str
    confidence: float
    drone_lat: float
    drone_lon: float
    altitude_m: float
    heading_deg: float
    pitch_deg: float
    box: Optional[Box] = None
    queued_seconds: float = 0.0      # how long it waited on the edge (outage)


class TelemetryRow(BaseModel):
    """One telemetry record per frame (sent even when nothing is detected)."""
    time: datetime
    frame_no: Optional[int] = None
    lat: float
    lon: float
    altitude_m: float
    heading_deg: float
    pitch_deg: float
    state: str
    location_label: Optional[str] = None
    queued_seconds: float = 0.0


class EdgeAlarm(BaseModel):
    """Local alarm raised by the edge backup rule (works offline): a person
    within the protected radius of the flight start point."""
    time: datetime
    frame_no: int
    object_type: str
    colour: str
    x_m: float
    y_m: float
    distance_m: float                # from the flight start point
    message: str
    queued_seconds: float = 0.0


class Batch(BaseModel):
    """What one upload contains. One batch per simulated second normally;
    after an outage, one big batch with everything that was queued."""
    sent_time: datetime
    rows: list[UploadRow] = Field(default_factory=list)
    telemetry: list[TelemetryRow] = Field(default_factory=list)
    alarms: list[EdgeAlarm] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Cloud side: reasoning results
# ---------------------------------------------------------------------------

class Sighting(BaseModel):
    object_id: str
    t: datetime
    x_m: float
    y_m: float


class CoverageInterval(BaseModel):
    """A stretch of time with the camera looking at roughly the same patch of ground."""
    start_t: datetime
    end_t: datetime
    footprint_wkt: str = ""          # ground patch seen, polygon in metres from the start point
    centre_x_m: float = 0.0
    centre_y_m: float = 0.0
    state: str = "hovering"


EVENT_TYPES = ("APPEARED", "LEFT_VIEW", "APPROACHING", "MOVING_AWAY", "STOPPED", "LOITER")


class Event(BaseModel):
    """A derived movement event (computed from sightings, never stored).

    There are no zones: movement is described relative to the flight start
    point (BUILD_SPEC_V2 4.4). `details` carries the numbers behind the event,
    e.g. {"distance_m": 18.2, "speed_kmh": 28, "direction": "NE"}.
    """
    object_id: str
    type: Literal["APPEARED", "LEFT_VIEW", "APPROACHING", "MOVING_AWAY", "STOPPED", "LOITER"]
    time: datetime                     # when it happened (observed), or end of the window if inferred.
                                       # STOPPED / LOITER: when the stop started.
    window_start: Optional[datetime] = None
    window_end: Optional[datetime] = None
    inferred: bool = False             # True if it happened while the object was not seen
    duration_s: Optional[int] = None   # STOPPED / LOITER: how long (None = still going at data end)
    detected_at: Optional[datetime] = None  # when the system could first know it
    details: dict = Field(default_factory=dict)


class Alert(BaseModel):
    id: Optional[int] = None
    t: datetime
    object_id: Optional[str] = None
    rule_id: str
    severity: str
    message: str
    reason: str
    source: str = "cloud"
    recommendation: Optional[str] = None


class FrameRecord(BaseModel):
    """One processed frame, as the frame lookup shows it."""
    frame_no: int                                        # position in time order within the session
    time: datetime
    image_name: Optional[str] = None
    drone_state: Optional[str] = None                    # hovering | flying
    drone_x_m: Optional[float] = None                    # drone position from the flight start point
    drone_y_m: Optional[float] = None
    altitude_m: Optional[float] = None
    heading_deg: Optional[float] = None
    objects: list[dict] = Field(default_factory=list)   # [{"object_id", "x_m", "y_m", "distance_m", ...}]
    description: str = ""
    thumbnail: Optional[str] = None                      # path of the thumbnail JPEG, if one was saved


class LogEntry(BaseModel):
    """One human-readable log line (an event in the brief's style)."""
    time: datetime
    object_id: str
    object_type: str
    colour: str
    kind: str          # an EVENT_TYPES value
    inferred: bool = False
    text: str
