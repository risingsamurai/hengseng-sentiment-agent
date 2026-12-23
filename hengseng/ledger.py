"""Forecasts are written to disk with a hash before their outcome exists, then scored later. Nothing here can be edited quietly."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from .config import ASSETS, ROOT

DIR = ROOT / "forecasts"


def _hash(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def lock(forecasts: dict[str, dict], summary: dict[str, dict], sources: list[str]) -> str | None:
    """Save forecasts for bars not already locked. Returns the file name, or None if there is nothing new."""
    DIR.mkdir(exist_ok=True)
    done = {(t, f["bar_known_at"]) for b in load() for t, f in b["forecasts"].items()}
    fresh = {t: f | {"crowd": summary[t]["direction"], "crowd_score": summary[t]["sentiment"]} for t, f in forecasts.items() if (t, f["bar_known_at"]) not in done}
    if not fresh:
        return None
    now = datetime.now(UTC)
    body = {"locked_at": now.isoformat(), "sources": sources, "forecasts": fresh}
    path = DIR / f"{now:%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(body | {"sha256": _hash(body)}, indent=1, ensure_ascii=False), encoding="utf8")
    return path.name


def load() -> list[dict]:
    out = []
    for p in sorted(DIR.glob("*.json")):
        b = json.loads(p.read_text(encoding="utf8"))
        claimed = b.pop("sha256")
        if _hash(b) != claimed:
            raise ValueError(f"{p.name} was changed after it was locked")
        out.append(b | {"file": p.name})
    return out


def score(prices: dict) -> pd.DataFrame:
    ex = {a.code: a.exchange for a in ASSETS}
    rows = []
    for b in load():
        locked = pd.Timestamp(b["locked_at"])
        for t, f in b["forecasts"].items():
            h = prices[t]["hourly"]
            nxt = h[h["known_at"] > pd.Timestamp(f["bar_known_at"])].head(1)
            if not len(nxt):
                continue
            n = nxt.iloc[0]
            if locked >= n["known_at"]:  # locked too late to count
                continue
            r = float(np.log(n["close"] / f["last_close"]))
            rows.append({"ticker": t, "exchange": ex[t], "locked_at": locked, "bar": n["known_at"], "last": f["last_close"], "forecast": f["price"],
                         "actual": float(n["close"]), "low": f["low"], "high": f["high"], "direction": f["direction"], "ret": r,
                         "hit": None if r == 0 else (r > 0) == (f["direction"] == "Up"), "inside": f["low"] <= n["close"] <= f["high"],
                         "crowd": f["crowd"], "crowd_hit": None if r == 0 or f["crowd"] == "Neutral" else (r > 0) == (f["crowd"] == "Bullish"),
                         "err_model": abs(f["raw_price"] / n["close"] - 1), "err_no_change": abs(f["last_close"] / n["close"] - 1)})
    return pd.DataFrame(rows)
