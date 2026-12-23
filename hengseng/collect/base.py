"""One row format for every source, so the rest of the pipeline never cares where a post came from."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime

import pandas as pd

from ..config import ASSETS, Asset

COLUMNS = ["post_id", "source", "kind", "exchange", "ticker", "ts", "text", "url", "author", "followers", "views", "likes",
           "dislikes", "reposts", "bull_votes", "bear_votes", "holder", "n_tickers", "collected_at"]


def anon(name: str | None) -> str:
    """Authors are stored as a short hash. We need to count distinct people, not know who they are."""
    return hashlib.sha256(("hengseng:" + (name or "")).encode()).hexdigest()[:12] if name else ""


def count(s: str | int | float | None) -> float:
    """'57.6K' -> 57600"""
    if s is None or s == "":
        return float("nan")
    m = re.match(r"\s*([\d.,]+)\s*([KkMm만천]?)", str(s))
    if not m:
        return float("nan")
    return float(m[1].replace(",", "")) * {"k": 1e3, "m": 1e6, "만": 1e4, "천": 1e3}.get(m[2].lower(), 1)


def tickers_in(text: str, exchange: str) -> list[Asset]:
    out = []
    for a in ASSETS:
        if a.exchange != exchange:
            continue
        t = a.excluded.sub(" ", text) if a.excluded else text
        if a.pattern.search(t):
            out.append(a)
    return out


def rows(exchange: str, text: str, ts: datetime, *, only: str | None = None, **kw) -> list[dict]:
    """One row per asset the post is about. `only` is for boards that belong to a single stock."""
    codes = [only] if only else [a.code for a in tickers_in(text, exchange)]
    if ts.tzinfo is None:
        raise ValueError("timestamps must carry a time zone")
    base = dict.fromkeys(COLUMNS) | {"kind": "social", "exchange": exchange, "ts": ts.astimezone(UTC), "text": text.strip(),
                                     "n_tickers": len(codes), "collected_at": datetime.now(UTC)} | kw
    return [base | {"ticker": c} for c in codes]


def frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=COLUMNS)
    for c in ("ts", "collected_at"):
        df[c] = pd.to_datetime(df[c], utc=True)
    for c in ("followers", "views", "likes", "dislikes", "reposts", "bull_votes", "bear_votes", "n_tickers"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.drop_duplicates(["source", "post_id", "ticker"]).sort_values("ts").reset_index(drop=True)
