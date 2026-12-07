"""Deterministic US equity session classifier and pre-scheduled macro calendar (2025-2027)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

_NY_TZ = ZoneInfo("America/New_York")

SessionBucket = Literal[
    "us_rth",
    "us_premarket_830",
    "us_afterhours",
    "us_overnight",
    "weekend_closed",
]

# Major US equity market holidays (NYSE/NASDAQ full closures) covering 2025-2027.
US_EQUITY_HOLIDAYS: frozenset[date] = frozenset(
    {
        # 2025
        date(2025, 1, 1),
        date(2025, 1, 20),
        date(2025, 2, 17),
        date(2025, 4, 18),
        date(2025, 5, 26),
        date(2025, 6, 19),
        date(2025, 7, 4),
        date(2025, 9, 1),
        date(2025, 11, 27),
        date(2025, 12, 25),
        # 2026
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 2, 16),
        date(2026, 4, 3),
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 11, 26),
        date(2026, 12, 25),
        # 2027
        date(2027, 1, 1),
        date(2027, 1, 18),
        date(2027, 2, 15),
        date(2027, 3, 26),
        date(2027, 5, 31),
        date(2027, 6, 18),
        date(2027, 7, 5),
        date(2027, 9, 6),
        date(2027, 11, 25),
        date(2027, 12, 24),
    }
)


@dataclass(frozen=True, slots=True)
class MacroEvent:
    """Scheduled high-impact US macro release known in advance (strictly no leak)."""

    event_id: str
    category: Literal["central_bank", "macro_print"]
    release_utc: datetime
    title: str


@dataclass(frozen=True, slots=True)
class SessionContext:
    """US equity trading-session flags and macro countdown at `as_of_utc`."""

    session_bucket: SessionBucket
    session_rth: bool
    session_weekend: bool
    session_macro_830: bool
    hours_to_us_open: float
    hours_to_macro_event: float
    imminent_macro_4h: bool
    imminent_macro_24h: bool


def _first_friday(year: int, month: int) -> date:
    d = date(year, month, 1)
    while d.weekday() != 4:
        d += timedelta(days=1)
    if d in US_EQUITY_HOLIDAYS:
        d += timedelta(days=7)
    return d


def _ny_to_utc(d: date, hour: int, minute: int) -> datetime:
    return datetime(d.year, d.month, d.day, hour, minute, tzinfo=_NY_TZ).astimezone(UTC)


# Official Federal Reserve FOMC announcement dates (14:00 ET) for 2026 & 2027
_FOMC_DATES: tuple[date, ...] = (
    # 2026
    date(2026, 1, 28),
    date(2026, 3, 18),
    date(2026, 4, 29),
    date(2026, 6, 17),
    date(2026, 7, 29),
    date(2026, 9, 16),
    date(2026, 10, 28),
    date(2026, 12, 9),
    # 2027
    date(2027, 1, 27),
    date(2027, 3, 17),
    date(2027, 4, 28),
    date(2027, 6, 16),
    date(2027, 7, 28),
    date(2027, 9, 15),
    date(2027, 10, 27),
    date(2027, 12, 8),
)

# Official 2026 BLS CPI release dates + 2027 schedule (08:30 ET)
_CPI_DATES: tuple[date, ...] = (
    date(2026, 1, 13),
    date(2026, 2, 13),
    date(2026, 3, 11),
    date(2026, 4, 10),
    date(2026, 5, 12),
    date(2026, 6, 10),
    date(2026, 7, 14),
    date(2026, 8, 12),
    date(2026, 9, 11),
    date(2026, 10, 14),
    date(2026, 11, 12),
    date(2026, 12, 10),
    date(2027, 1, 13),
    date(2027, 2, 10),
    date(2027, 3, 10),
)


def _build_macro_schedule() -> tuple[MacroEvent, ...]:
    events: list[MacroEvent] = []
    for d in _FOMC_DATES:
        events.append(
            MacroEvent(
                event_id=f"fomc_{d.strftime('%Y%m%d')}",
                category="central_bank",
                release_utc=_ny_to_utc(d, 14, 0),
                title="Scheduled Federal Reserve FOMC policy rate decision and statement.",
            )
        )
    for d in _CPI_DATES:
        events.append(
            MacroEvent(
                event_id=f"cpi_{d.strftime('%Y%m%d')}",
                category="macro_print",
                release_utc=_ny_to_utc(d, 8, 30),
                title="Scheduled US Consumer Price Index (CPI) inflation release.",
            )
        )
    for year in (2025, 2026, 2027):
        for month in range(1, 13):
            nfp_day = _first_friday(year, month)
            events.append(
                MacroEvent(
                    event_id=f"nfp_{nfp_day.strftime('%Y%m%d')}",
                    category="macro_print",
                    release_utc=_ny_to_utc(nfp_day, 8, 30),
                    title="Scheduled US Nonfarm Payrolls (NFP) employment release.",
                )
            )
    events.sort(key=lambda ev: ev.release_utc)
    return tuple(events)


MACRO_SCHEDULE: tuple[MacroEvent, ...] = _build_macro_schedule()


def _is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in US_EQUITY_HOLIDAYS


def _hours_to_next_us_open(ny_dt: datetime) -> float:
    d = ny_dt.date()
    today_open = datetime(d.year, d.month, d.day, 9, 30, tzinfo=_NY_TZ)
    if _is_trading_day(d) and ny_dt < today_open:
        return (today_open - ny_dt).total_seconds() / 3600.0
    if _is_trading_day(d) and today_open <= ny_dt < datetime(
        d.year, d.month, d.day, 16, 0, tzinfo=_NY_TZ
    ):
        return 0.0
    probe = d + timedelta(days=1)
    for _ in range(10):
        if _is_trading_day(probe):
            nxt = datetime(probe.year, probe.month, probe.day, 9, 30, tzinfo=_NY_TZ)
            return (nxt - ny_dt).total_seconds() / 3600.0
        probe += timedelta(days=1)
    return 72.0


def get_imminent_macro_events(
    as_of_utc: datetime,
    *,
    within_hours: float = 24.0,
) -> tuple[tuple[MacroEvent, float], ...]:
    """Return scheduled future macro events within `(0, within_hours]` of `as_of_utc`."""
    utc_dt = as_of_utc.astimezone(UTC)
    hits: list[tuple[MacroEvent, float]] = []
    for ev in MACRO_SCHEDULE:
        delta_h = (ev.release_utc - utc_dt).total_seconds() / 3600.0
        if 0.0 < delta_h <= within_hours:
            hits.append((ev, delta_h))
    return tuple(hits)


def classify_us_equity_session(as_of_utc: datetime) -> SessionContext:
    """Classify the US market session and scheduled macro countdown at `as_of_utc`."""
    utc_dt = as_of_utc.astimezone(UTC)
    ny_dt = utc_dt.astimezone(_NY_TZ)
    d = ny_dt.date()
    hhmm = ny_dt.hour * 60 + ny_dt.minute

    is_holiday_or_wknd = not _is_trading_day(d)
    rth_open = 9 * 60 + 30
    rth_close = 16 * 60
    pre_open = 4 * 60
    after_close = 20 * 60

    session_rth = (not is_holiday_or_wknd) and (rth_open <= hhmm < rth_close)
    # 8:30 ET morning impulse / scheduled print window spans [07:30, 09:30) ET on weekdays
    in_830_window = (not is_holiday_or_wknd) and ((7 * 60 + 30) <= hhmm < rth_open)

    if is_holiday_or_wknd:
        bucket: SessionBucket = "weekend_closed"
    elif session_rth:
        bucket = "us_rth"
    elif in_830_window or (pre_open <= hhmm < rth_open):
        bucket = "us_premarket_830"
    elif rth_close <= hhmm < after_close:
        bucket = "us_afterhours"
    else:
        bucket = "us_overnight"

    hours_open = _hours_to_next_us_open(ny_dt)
    next_events = get_imminent_macro_events(utc_dt, within_hours=168.0)
    hours_macro = next_events[0][1] if next_events else 168.0
    imminent_4h = hours_macro <= 4.0
    imminent_24h = hours_macro <= 24.0
    session_macro_830 = in_830_window or ((not is_holiday_or_wknd) and imminent_4h)

    return SessionContext(
        session_bucket=bucket,
        session_rth=session_rth,
        session_weekend=is_holiday_or_wknd,
        session_macro_830=session_macro_830,
        hours_to_us_open=round(hours_open, 3),
        hours_to_macro_event=round(hours_macro, 3),
        imminent_macro_4h=imminent_4h,
        imminent_macro_24h=imminent_24h,
    )
