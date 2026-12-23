"""Run every collector that can run, keep what each returned, and say plainly what is missing."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pandas as pd

from ..config import LOOKBACK_DAYS, RAW, Budget, key
from . import aastocks, apify, exa, telegram
from .base import frame

log = logging.getLogger("hengseng")
STORE = RAW / "posts.pkl"


def collect(days: int = LOOKBACK_DAYS, only: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    since, budget, status = datetime.now(UTC) - timedelta(days=days), Budget(), {}
    jobs: dict[str, tuple[str, Callable]] = {
        "telegram": ("", lambda: (telegram.collect(since), [])),
        "aastocks": ("", lambda: (aastocks.collect(since), [])),
        "naver": ("APIFY_TOKEN", lambda: apify.naver(since, budget)),
        "lihkg": ("APIFY_TOKEN", lambda: apify.lihkg(since, budget)),
        "exa": ("EXA_API_KEY", lambda: (exa.collect(since, budget), [])),
    }

    def run(name: str) -> pd.DataFrame:
        need, job = jobs[name]
        if need and not key(need):
            status[name] = {"state": "skipped", "reason": f"{need} is not set"}
            return frame([])
        try:
            records, runs = job()
        except Exception as e:  # one broken source must not stop the others
            log.warning("%s failed: %s", name, e)
            status[name] = {"state": "failed", "reason": f"{type(e).__name__}: {e}"[:300]}
            return frame([])
        df = frame(records)
        status[name] = {"state": "ok", "rows": len(df), "runs": runs}
        return df

    names = [n for n in jobs if not only or n in only]
    with ThreadPoolExecutor(len(names)) as pool:
        new = pd.concat(list(pool.map(run, names)), ignore_index=True)
    return merge(new), status


def merge(new: pd.DataFrame) -> pd.DataFrame:
    """Append to the local store. Running daily builds a longer history than any single run can afford."""
    RAW.mkdir(parents=True, exist_ok=True)
    old = pd.read_pickle(STORE) if STORE.exists() else frame([])
    both = pd.concat([d for d in (old, new) if len(d)], ignore_index=True) if len(old) or len(new) else new
    both = both.sort_values("collected_at").drop_duplicates(["source", "post_id", "ticker"], keep="last").sort_values("ts").reset_index(drop=True)
    both.to_pickle(STORE)
    return both


def coverage(posts: pd.DataFrame, since: datetime) -> pd.DataFrame:
    """How far back each source really reaches for each stock. Busy boards hit the spending cap long before ten days."""
    p = posts[posts["ts"] >= since]
    c = p.groupby(["exchange", "ticker", "source"]).agg(posts=("post_id", "nunique"), authors=("author", "nunique"), first=("ts", "min"), last=("ts", "max")).reset_index()
    c["days_covered"] = (c["last"].max() - c["first"]).dt.total_seconds() / 86400 if len(c) else []
    return c
