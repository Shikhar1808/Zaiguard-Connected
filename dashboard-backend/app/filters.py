"""Shared query helpers: time ranges and alert filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, Query

RANGES = {"1h": timedelta(hours=1), "24h": timedelta(hours=24), "7d": timedelta(days=7),
          "30d": timedelta(days=30), "90d": timedelta(days=90)}

ALERT_COLUMNS = """
    alert_id, pipeline, tier, camera_id, zone_id, zone_label, raw_confidence,
    effective_conf, timestamp, evidence_frame_ref, involved_ids, suppression_score,
    operator_action, action_at
"""

# Rows are stamped by the camera, engine or database clock, which can run ahead
# of ours; without this, the newest rows look like the future and go uncounted.
# shortcut: covers up to 1 min of clock difference; beyond that, sync the clocks (NTP)
CLOCK_SKEW = timedelta(minutes=1)

STATUS_SQL = {
    "pending": "operator_action IS NULL",
    "confirmed": "operator_action = 'confirmed'",
    "dismissed": "operator_action = 'dismissed'",
    "reviewed": "operator_action IS NOT NULL",
}


@dataclass
class TimeRange:
    start: datetime
    end: datetime
    rolling: bool = False      # ends "now" rather than at a time the user chose

    @property
    def until(self) -> datetime:
        """Upper bound for SQL filters (`end` stays exact for spans and labels)."""
        return self.end + CLOCK_SKEW if self.rolling else self.end

    @property
    def span(self) -> timedelta:
        return self.end - self.start

    def bucket(self) -> timedelta:
        """Sensible chart bucket for the span (passed to time_bucket())."""
        if self.span <= timedelta(hours=2):
            return timedelta(minutes=5)
        if self.span <= timedelta(days=2):
            return timedelta(hours=1)
        if self.span <= timedelta(days=14):
            return timedelta(hours=6)
        return timedelta(days=1)

    def bucket_label(self) -> str:
        secs = int(self.bucket().total_seconds())
        return {300: "5 minutes", 3600: "1 hour", 21600: "6 hours", 86400: "1 day"}[secs]


def _parse_dt(v: str) -> datetime:
    try:
        d = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(422, f"Invalid datetime: {v}") from exc
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def time_range(
    range: str = Query("24h", description="1h | 24h | 7d | 30d | 90d | custom"),  # noqa: A002
    start: str | None = Query(None, alias="from"),
    end: str | None = Query(None, alias="to"),
) -> TimeRange:
    now = datetime.now(timezone.utc)
    if start or end:
        s = _parse_dt(start) if start else now - RANGES["24h"]
        e = _parse_dt(end) if end else now
    else:
        if range not in RANGES:
            raise HTTPException(422, f"range must be one of {sorted(RANGES)}")
        s, e = now - RANGES[range], now
    if s >= e:
        raise HTTPException(422, "'from' must be before 'to'")
    return TimeRange(s, e, rolling=not end)


def display_tz(tz: str = Query("UTC", description="IANA timezone for hour/day grouping")) -> str:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(422, f"Unknown timezone: {tz}") from exc
    return tz


class Where:
    """Accumulates SQL conditions with positional asyncpg parameters."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.args: list = []

    def add(self, sql: str, *values) -> "Where":
        for v in values:
            self.args.append(v)
            sql = sql.replace("?", f"${len(self.args)}", 1)
        self.parts.append(sql)
        return self

    def sql(self) -> str:
        return ("WHERE " + " AND ".join(self.parts)) if self.parts else ""


def alert_where(tr: TimeRange | None, pipeline: str | None = None, tier: str | None = None,
                camera: str | None = None, status: str | None = None, q: str | None = None) -> Where:
    w = Where()
    if tr:
        w.add("timestamp >= ?", tr.start).add("timestamp <= ?", tr.until)
    if pipeline:
        w.add("pipeline = ANY(?)", pipeline.split(","))
    if tier:
        w.add("tier = ANY(?)", [t.upper() for t in tier.split(",")])
    if camera:
        w.add("camera_id = ANY(?)", camera.split(","))
    if status:
        if status not in STATUS_SQL:
            raise HTTPException(422, f"status must be one of {sorted(STATUS_SQL)}")
        w.parts.append(STATUS_SQL[status])
    if q:
        like = f"%{q.strip()}%"
        w.add("(camera_id ILIKE ? OR zone_label ILIKE ? OR alert_id ILIKE ? OR pipeline ILIKE ?)",
              like, like, like, like)
    return w
