"""Keep locking a forecast after every hourly close until a given time (UTC)."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta

from .agent import quick_forecast

log = logging.getLogger("hengseng")


def loop(until: datetime, minutes: tuple[int, ...] = (22, 47)) -> None:
    while (now := datetime.now(UTC)) < until:
        nxt = min(t for h in (0, 1) for m in minutes if (t := now.replace(minute=m, second=0, microsecond=0) + timedelta(hours=h)) > now)
        time.sleep(max(1, (nxt - now).total_seconds()))
        for attempt in range(2):
            try:
                log.info("%s locked: %s", datetime.now(UTC).strftime("%H:%M"), quick_forecast())
                break
            except Exception as e:  # keep the loop alive through a network blip
                log.warning("attempt %d failed: %s", attempt + 1, e)
                time.sleep(60)
