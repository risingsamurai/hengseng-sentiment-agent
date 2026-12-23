"""Support and resistance from three independent angles, merged into zones.

  traded   where the most volume changed hands (people have a cost there)
  turned   where the price reversed before (swing highs and lows)
  crowd    prices people name in posts: average costs (평단), calls (見400, 20만전자) and broker targets

A level backed by several angles ranks above a strong level from one angle.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import BY_CODE, Asset

NUM = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
KR_MAN = re.compile(r"(\d{1,3}(?:\.\d)?)\s?만\s?(?:(\d)\s?천)?\s?(?:원|전자|닉스|현차|에어로|엔솔|대|층|선|에|까지|간다|가자|찍|돌파|만)?")
KR_WON = re.compile(r"(\d{1,3}(?:,\d{3})+|\d{5,7})\s?원")
HK_WORD = re.compile(rf"(?:見|睇|上到|上返|跌到|落到|守|穿|破|目標價?(?:至|為|由)?|入咗|買入價|平均價?|成本|接貨價?)\s?\$?{NUM}(?!\s?[%％點点億亿萬万股隻年月日倍])")
HK_UNIT = re.compile(rf"\$\s?{NUM}(?!\s?[%％億亿萬万])|{NUM}\s?(?:蚊|港元|元)(?!人民)")
COST = re.compile(r"평단|평균\s?단가|물렸|물린|成本|平均價|入咗|接貨|坐艇|蟹")
TARGET = re.compile(r"목표\s?주?가|TP|目標|上調|下調")


def crowd_prices(text: str, asset: Asset, price: float) -> list[tuple[float, str]]:
    found = []
    for line in re.split(r"[\n。！!]", text):
        kind = "cost" if COST.search(line) else "target" if TARGET.search(line) else "call"
        if asset.exchange == "KRX":
            v = [float(a) * 1e4 + (int(b) * 1e3 if b else 0) for a, b in KR_MAN.findall(line)]
            v += [float(a.replace(",", "")) for a in KR_WON.findall(line)]
        else:
            v = [float(a.replace(",", "")) for a in HK_WORD.findall(line)]
            v += [float((a or b).replace(",", "")) for a, b in HK_UNIT.findall(line)]
        found += [(x, kind) for x in dict.fromkeys(v) if 0.65 * price <= x <= 1.35 * price]
    return found


def atr(h: pd.DataFrame, days: int = 14) -> float:
    d = h.groupby("day").agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    prev = d["close"].shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - prev).abs(), (d["low"] - prev).abs()], axis=1).max(axis=1)
    return float(tr.tail(days).mean())


def _traded(h: pd.DataFrame, step: float) -> list[tuple[float, float]]:
    """Spread each bar's volume over its range, smooth, and keep the peaks."""
    lo, hi = h["low"].min(), h["high"].max()
    grid = np.arange(lo, hi + step, step)
    vol = np.zeros(len(grid))
    for low, high, v in h[["low", "high", "volume"]].dropna().itertuples(index=False):
        a, b = np.searchsorted(grid, [low, high])
        vol[a:b + 1] += v / (b - a + 1)
    s = np.convolve(vol, [0.25, 0.5, 0.25], "same")
    peaks = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] > np.median(s)]
    top = s.max() or 1
    return [(float(grid[i]), float(s[i] / top)) for i in peaks]


def _turned(h: pd.DataFrame, k: int = 5) -> list[tuple[float, float]]:
    hi, lo, n = h["high"].to_numpy(), h["low"].to_numpy(), len(h)
    out = []
    for i in range(k, n - k):
        age = 0.5 ** ((n - i) / 200)
        if hi[i] == hi[i - k:i + k + 1].max():
            out.append((float(hi[i]), 0.3 + 0.7 * age))
        if lo[i] == lo[i - k:i + k + 1].min():
            out.append((float(lo[i]), 0.3 + 0.7 * age))
    return out


def find(h: pd.DataFrame, crowd: list[tuple[float, str]] | None = None, days: int = 60, keep: int = 2) -> dict:
    recent = h[h["day"].isin(h["day"].unique()[-days:])]
    price, a = float(h["close"].iloc[-1]), atr(h)
    step = a / 6
    points = [(p, w, "traded") for p, w in _traded(recent, step)] + [(p, w * 0.8, "turned") for p, w in _turned(recent)]
    if crowd:
        counts = pd.Series([round(p / step) * step for p, _ in crowd]).value_counts()
        points += [(float(p), min(1.0, 0.35 + 0.2 * n), "crowd") for p, n in counts.items()]
    zones: list[dict] = []
    for p, w, why in sorted(points, key=lambda x: -x[1]):
        z = next((z for z in zones if abs(z["price"] - p) <= a * 0.25), None)
        if z is None:
            zones.append({"price": p, "by": {why: w}})
        else:
            z["by"][why] = min(1.5, max(z["by"].get(why, 0), w) + 0.1)
    for z in zones:
        z["strength"] = sum(z["by"].values()) + 0.4 * (len(z["by"]) - 1)
        z["distance_atr"] = (z["price"] - price) / a
        z["why"] = sorted(z["by"])
    near = [z for z in zones if 0.15 <= abs(z["distance_atr"]) <= 5]

    def pick(side: int) -> list[dict]:
        side_z = [z for z in near if np.sign(z["distance_atr"]) == side]
        best = sorted(side_z, key=lambda z: -z["strength"] / (1 + 0.25 * abs(z["distance_atr"])))[:keep]
        return [{k: z[k] for k in ("price", "strength", "why", "distance_atr")} for z in sorted(best, key=lambda z: abs(z["distance_atr"]))]

    return {"support": pick(-1), "resistance": pick(1), "atr": a, "price": price}


def check_levels(h: pd.DataFrame, every: int = 5, ahead_days: int = 5, seed: int = 0) -> dict:
    """Do these levels hold better than arbitrary prices at the same kind of distance?

    Walk forward: draw levels from past bars, wait for a touch in the next days, then see whether price first moves half
    an ATR back (held) or half an ATR through (broke). The control repeats this with levels moved to random distances.
    """
    rng, days = np.random.default_rng(seed), h["day"].unique()
    real, fake = [], []

    def outcome(future: pd.DataFrame, level: float, side: int, a: float) -> float | None:
        hi, lo = future["high"].to_numpy(), future["low"].to_numpy()
        touch = np.flatnonzero(lo <= level) if side < 0 else np.flatnonzero(hi >= level)
        if not len(touch):
            return None
        for i in range(touch[0] + 1, len(hi)):
            broke = lo[i] <= level - a / 2 if side < 0 else hi[i] >= level + a / 2
            held = hi[i] >= level + a / 2 if side < 0 else lo[i] <= level - a / 2
            if broke or held:
                return None if broke and held else float(held)
        return None

    for i in range(80, len(days) - ahead_days, every):
        past, future = h[h["day"] < days[i]], h[(h["day"] >= days[i]) & (h["day"] < days[i + ahead_days])]
        f = find(past, keep=1)
        for name, side in (("support", -1), ("resistance", 1)):
            for z in f[name]:
                real.append(outcome(future, z["price"], side, f["atr"]))
                for _ in range(5):
                    p = f["price"] + side * f["atr"] * rng.uniform(0.5, 1.5) * abs(z["distance_atr"])
                    fake.append(outcome(future, p, side, f["atr"]))
    r, k = [x for x in real if x is not None], [x for x in fake if x is not None]
    return {"touched": len(r), "held": float(np.mean(r)) if r else None, "control_touched": len(k), "control_held": float(np.mean(k)) if k else None}


def levels_for(code: str, h: pd.DataFrame, posts: pd.DataFrame) -> dict:
    a, price = BY_CODE[code], float(h["close"].iloc[-1])
    crowd = [c for t in posts.loc[posts["ticker"] == code, "focus"].drop_duplicates() for c in crowd_prices(t, a, price)]
    out = find(h, crowd)
    s = pd.DataFrame(crowd, columns=["price", "kind"])
    out["crowd"] = {k: {"n": int(len(g)), "median": float(g["price"].median())} for k, g in s.groupby("kind")}
    return out
