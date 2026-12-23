"""Hourly and daily bars from Yahoo's public chart feed.

A bar is stamped with the time it OPENS. `known_at` is the first moment its close is known; every join between posts
and prices uses `known_at`, so a post can only influence bars that close after it was written.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pandas as pd
import requests

from .config import ASSETS, CACHE, EXCHANGES, Exchange

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
# Local time at which the close is known, for bars that are not a plain 60 minutes: lunch break, closing auction, half days.
CLOSES = {"HKEX": {"11:30": "12:00", "12:06": "12:10", "15:30": "16:10"}, "KRX": {"15:00": "15:30"}}

DELAY = {"HKEX": timedelta(minutes=16), "KRX": timedelta(minutes=21)}  # Yahoo quotes are delayed, so a bar is only final after this


def _fetch(sym: str, interval: str, start: datetime) -> tuple[pd.DataFrame, dict]:
    for attempt in range(4):
        r = requests.get(URL.format(sym=sym), headers={"User-Agent": "Mozilla/5.0"}, timeout=30, params={
            "interval": interval, "period1": int(start.timestamp()), "period2": int(time.time()), "includePrePost": "false"})
        if r.ok:
            break
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    df = pd.DataFrame(res["indicators"]["quote"][0]).assign(ts=pd.to_datetime(res["timestamp"], unit="s", utc=True))
    return df[["ts", "open", "high", "low", "close", "volume"]].dropna(subset=["close"]), res["meta"]


def clean_hourly(df: pd.DataFrame, ex: Exchange, now: datetime) -> pd.DataFrame:
    """Keep regular-session bars only, stamp when each close became known, and drop the bar still being traded."""
    local = df["ts"].dt.tz_convert(ex.tz)
    slot = local.dt.strftime("%H:%M")
    df = df.assign(slot=slot, day=local.dt.strftime("%Y-%m-%d"))[slot.isin(ex.bar_opens)]
    special = df["slot"].map(CLOSES[ex.code])
    ends = pd.to_datetime(df["day"] + " " + special.fillna("00:00")).dt.tz_localize(ex.tz).dt.tz_convert("UTC")
    df["known_at"] = ends.where(special.notna(), df["ts"] + timedelta(hours=1))
    return df[df["known_at"] + DELAY[ex.code] <= now].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def add_korean_close(h: pd.DataFrame, daily: pd.DataFrame, ex: Exchange) -> pd.DataFrame:
    """Yahoo's hourly history has no 15:00-15:30 bar for Korea, so the closing auction is missing.

    Rebuild that bar from the official daily close. It has no volume, and its range only covers open and close.
    """
    day = daily["ts"].dt.tz_convert(ex.tz).dt.strftime("%Y-%m-%d")
    official = pd.Series(daily["close"].to_numpy(), index=day)
    last = h.groupby("day").tail(1)
    last = last[(last["slot"] == "14:00") & last["day"].isin(official.index)]
    close = last["day"].map(official)
    ts = pd.to_datetime(last["day"] + " 15:00").dt.tz_localize(ex.tz).dt.tz_convert("UTC")
    extra = pd.DataFrame({"ts": ts, "open": last["close"], "close": close, "high": pd.concat([last["close"], close], axis=1).max(axis=1),
                          "low": pd.concat([last["close"], close], axis=1).min(axis=1), "volume": float("nan"), "slot": "15:00",
                          "day": last["day"], "known_at": ts + timedelta(minutes=30)})
    return pd.concat([h, extra]).sort_values("ts").reset_index(drop=True)


def load(now: datetime | None = None) -> dict[str, dict]:
    """{'0700': {'hourly': df, 'daily': df, 'price': 360.6}, '^HSI': {...}}"""
    now = now or datetime.now(UTC)
    jobs = [(a.code, a.yahoo, EXCHANGES[a.exchange]) for a in ASSETS] + [(e.index, e.index, e) for e in EXCHANGES.values()]

    def one(job):
        code, sym, ex = job
        h, meta = _fetch(sym, "1h", now - timedelta(days=725))
        d, _ = _fetch(sym, "1d", now - timedelta(days=800))
        h = clean_hourly(h, ex, now)
        if ex.code == "KRX":
            h = add_korean_close(h, d, ex)
            h = h[h["known_at"] + DELAY[ex.code] <= now].reset_index(drop=True)
        return code, {"hourly": h, "daily": d.reset_index(drop=True), "price": meta.get("regularMarketPrice"),
                      "price_time": meta.get("regularMarketTime")}

    with ThreadPoolExecutor(6) as pool:
        out = dict(pool.map(one, jobs))
    pd.to_pickle(out, CACHE / "prices.pkl")
    return out
