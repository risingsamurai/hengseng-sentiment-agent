"""Price and sentiment features, all measured at the moment a bar closes (`known_at`)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ASSETS, EXCHANGES

PRICE_FEATURES = ["z1", "z2", "z3", "mom7", "mom35", "range_pos", "vol_surprise", "idx1", "idx7", "rel1", "gap", "overnight",
                  "z1_overnight", "idx1_overnight"]
SENTIMENT_FEATURES = ["impulse", "surprise", "attention_dir"]
SOURCE_WEIGHT = {"naver": 1.0, "lihkg": 1.0, "telegram": 1.0, "aastocks": 0.8, "exa": 0.8}
LATENCY = pd.Timedelta(minutes=2)
HALF_LIFE_H = 6.0
HALF_DAY = "12:06"  # Hong Kong's closing bar on Christmas Eve and similar days


def _vol(r: pd.Series) -> pd.Series:
    return np.sqrt((r**2).ewm(halflife=20, min_periods=15).mean())


def slot_vol(r: pd.Series, slot: pd.Series, first: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Volatility per hour of the day: known before each bar, after each bar, and for a half-day close.

    Half-day closes come about three times a year, too few for an estimate of their own, so they borrow it from every
    bar that does not open a day. Without this, one half day would leave the features empty for the following week.
    """
    after = r.groupby(slot).transform(_vol)
    half_day = _vol(r.where(slot != first))
    before = after.groupby(slot).shift(1).where(slot != HALF_DAY, half_day.shift(1))
    return before, after, half_day


def _one(h: pd.DataFrame, idx: pd.Series) -> pd.DataFrame:
    d = h[["ts", "known_at", "slot", "day", "open", "high", "low", "close", "volume"]].copy()
    d["r"] = np.log(d["close"]).diff()
    # Volatility depends strongly on the hour (the first bar holds the overnight gap), so scale per slot, using the past only.
    first = h["slot"].iloc[0:8].min()
    d["sigma"], after, half_day = slot_vol(d["r"], d["slot"], first)
    d["z"] = (d["r"] / d["sigma"]).clip(-5, 5)
    d["next_slot"] = d["slot"].shift(-1)
    d["overnight"] = (d["day"] != d["day"].shift(-1)).astype(float)
    d.loc[d.index[-1], ["next_slot", "overnight"]] = _next_slot(d, first)
    latest = {s: g for s, g in after.groupby(d["slot"])} | {HALF_DAY: half_day}
    d["sigma_next"] = np.nan
    for s, v in latest.items():  # the newest volatility known for the slot that comes next
        known = v.reindex(d.index).ffill()
        d.loc[d["next_slot"] == s, "sigma_next"] = known[d["next_slot"] == s]
    d["y"] = (d["r"].shift(-1) / d["sigma_next"]).clip(-6, 6)
    d["r_next"], d["label_at"] = d["r"].shift(-1), d["known_at"].shift(-1)  # when the outcome became known

    d["z1"], d["z2"], d["z3"] = d["z"], d["z"].shift(1), d["z"].shift(2)
    d["mom7"], d["mom35"] = d["z"].rolling(7).sum() / 7**0.5, d["z"].rolling(35).sum() / 35**0.5
    hi, lo = d["high"].rolling(35).max(), d["low"].rolling(35).min()
    d["range_pos"] = ((d["close"] - lo) / (hi - lo) - 0.5).fillna(0)
    logv = np.log(d["volume"].where(d["volume"] > 0))
    d["vol_surprise"] = (logv - logv.groupby(d["slot"]).transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1))).clip(-3, 3).fillna(0)
    d["gap"] = np.where(d["day"] != d["day"].shift(1), d["z"], 0.0)
    i = idx.reindex(d["ts"]).to_numpy()
    ir = pd.Series(np.log(i), index=d.index).ffill().diff()
    isig = slot_vol(ir, d["slot"], first)[0]
    iz = (ir / isig).clip(-5, 5).fillna(0)
    d["idx1"], d["idx7"], d["rel1"] = iz, iz.rolling(7).sum() / 7**0.5, d["z"] - iz
    d["z1_overnight"], d["idx1_overnight"] = d["z1"] * d["overnight"], iz * d["overnight"]
    return d


def _next_slot(d: pd.DataFrame, first: str) -> list:
    """The slot after the newest bar. A normal session is assumed; half days are the only exception."""
    order = sorted(d["slot"].iloc[-200:].unique())
    order = [s for s in order if s != HALF_DAY]
    s = d["slot"].iloc[-1]
    return [first, 1.0] if s == order[-1] or s not in order else [order[order.index(s) + 1], 0.0]


def price_panel(prices: dict) -> pd.DataFrame:
    parts = []
    for a in ASSETS:
        idx = prices[EXCHANGES[a.exchange].index]["hourly"].set_index("ts")["close"]
        parts.append(_one(prices[a.code]["hourly"], idx).assign(ticker=a.code, exchange=a.exchange))
    return pd.concat(parts, ignore_index=True)


def dedupe(posts: pd.DataFrame) -> pd.DataFrame:
    """The same story is often forwarded across channels. Keep its first appearance and count the copies."""
    k = posts["focus"].str.replace(r"[^\w가-힣一-鿿]", "", regex=True).str[:60]
    p = posts.assign(_k=k).sort_values("ts")
    p["copies"] = p.groupby(["ticker", "_k"])["_k"].transform("size")
    return p.drop_duplicates(["ticker", "_k"]).drop(columns="_k")


def weights(p: pd.DataFrame) -> np.ndarray:
    """Only facts fixed at posting time. Views and likes keep growing afterwards, so using them here would leak the future."""
    reach = np.log10(p["followers"].fillna(100).clip(lower=100)) / 4
    w = p["source"].map(SOURCE_WEIGHT).fillna(1) * reach * np.where(p["recap"].astype(bool), 0.3, 1.0) / np.sqrt(p["n_tickers"].clip(lower=1))
    if "holder" in p:
        w = w * np.where(p["holder"].map(lambda v: v is True), 1.25, 1.0)
    return w.to_numpy(float)


def sentiment_panel(panel: pd.DataFrame, posts: pd.DataFrame) -> pd.DataFrame:
    """Add sentiment features. A post counts for a bar only if it was written at least two minutes before the bar closed."""
    posts = dedupe(posts)
    posts = posts.assign(w=weights(posts))
    out = []
    for t, d in panel.sort_values("known_at").groupby("ticker"):
        p = posts[posts["ticker"] == t].sort_values("ts")
        ts, s, w = p["ts"].to_numpy("datetime64[ns]"), p["sentiment"].to_numpy(float), p["w"].to_numpy(float)
        cut = (d["known_at"] - LATENCY).to_numpy("datetime64[ns]")
        d, prev = d.copy(), np.r_[cut[:1] - np.timedelta64(1, "h"), cut[:-1]]
        hi, lo = np.searchsorted(ts, cut, "right"), np.searchsorted(ts, prev, "right")
        day = np.searchsorted(ts, cut - np.timedelta64(24, "h"), "right")
        imp, lev, n24 = np.zeros(len(d)), np.zeros(len(d)), hi - day
        for i in range(len(d)):
            if hi[i] > lo[i]:
                sl = slice(lo[i], hi[i])
                imp[i] = (w[sl] * s[sl]).sum() / (w[sl].sum() + 1.0)
            back = np.searchsorted(ts, cut[i] - np.timedelta64(72, "h"), "right")
            if hi[i] > back:
                sl = slice(back, hi[i])
                k = w[sl] * 0.5 ** ((cut[i] - ts[sl]) / np.timedelta64(1, "h") / HALF_LIFE_H)
                lev[i] = (k * s[sl]).sum() / (k.sum() + 1.0)
        d["impulse"], d["level"], d["mentions_24h"] = imp, lev, n24
        base = d["level"].rolling(35, min_periods=7).mean().shift(1)
        d["surprise"] = d["level"] - base.fillna(0)
        c = np.log1p(d["mentions_24h"])
        d["attention"] = (c - c.rolling(35, min_periods=7).mean().shift(1)).fillna(0)
        d["attention_dir"] = d["attention"].clip(lower=0) * np.sign(d["level"]) * d["level"].abs() ** 0.5
        out.append(d)
    return pd.concat(out).sort_index()
