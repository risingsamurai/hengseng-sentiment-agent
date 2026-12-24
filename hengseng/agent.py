"""The run: collect -> score text -> build features -> validate -> forecast -> lock -> report."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

import pandas as pd

from . import collect, ledger, prices, snapshot
from . import features as F
from . import model as M
from .collect import aastocks
from .collect.base import frame
from .config import ASSETS, CACHE, EXCHANGES, LOOKBACK_DAYS, REPORTS
from .text.sentiment import SentimentModel

log = logging.getLogger("hengseng")
VOTE_FILE, LONG_FILE = CACHE / "votes.pkl", CACHE / "hk_headlines.pkl"
# Other large Hong Kong stocks whose voted headlines train the Chinese model.
EXTRA_HK = [
    "0005", "0388", "0941", "1299", "2318", "0939", "1398", "3988", "0883", "0857", "0386", "0981", "1024", "9618", "9999",
    "9888", "2015", "9868", "9866", "0175", "2333", "1347", "0992", "2020", "2331", "0016", "0001", "0027", "1928", "0003",
    "0002", "0011", "2388", "0267", "0762", "0728", "6618", "0241", "2269", "1801", "1177", "2899", "1088", "0268", "9992",
]


def training_votes() -> pd.DataFrame:
    """Voted headlines from many Hong Kong stocks. Slow to collect, so kept on disk."""
    if not VOTE_FILE.exists():
        log.info("collecting voted headlines for the Chinese model (a few minutes, first run only)")
        since = datetime.now(UTC) - timedelta(days=30)
        frame([r for c in EXTRA_HK + [a.code for a in ASSETS if a.exchange == "HKEX"] for r in aastocks.stock(c, since, 8)]).to_pickle(VOTE_FILE)
    return pd.read_pickle(VOTE_FILE)


def long_headlines() -> pd.DataFrame:
    if not LONG_FILE.exists():
        log.info("collecting six months of Hong Kong headlines (a few minutes, first run only)")
        frame(aastocks.collect(datetime.now(UTC) - timedelta(days=200), 110)).to_pickle(LONG_FILE)
    return pd.read_pickle(LONG_FILE)


def full_sources(posts: pd.DataFrame, cov: pd.DataFrame, need_days: float = 6) -> pd.DataFrame:
    """The backtest may only use sources that reach back far enough. A board capped at six hours would look like a mention spike."""
    ok = {(r.ticker, r.source) for r in cov.itertuples() if r.days_covered >= need_days}
    return posts[[(t, s) in ok for t, s in zip(posts["ticker"], posts["source"], strict=True)]]


def validate(wf: pd.DataFrame, posts: pd.DataFrame, start: pd.Timestamp) -> tuple[dict, dict]:
    """Ten-day test per exchange. Returns the report and the sentiment adjustment to use for the live forecast."""
    report, overlays = {}, {}
    d = F.sentiment_panel(wf[wf["known_at"] >= start - pd.Timedelta(days=14)], posts)
    d = d[d["known_at"] >= start]
    for ex, g in d.groupby("exchange"):
        o = M.overlay_walk_forward(g)
        sentiment_only = o.assign(only=o["signal"])
        overlays[ex] = M.fit_overlay(g.assign(resid=g["y"] - g["base"]))
        report[ex] = {"price_only": M.metrics(o, "base"), "with_sentiment": M.metrics(o, "combined"),
                      "sentiment_only": M.metrics(sentiment_only[sentiment_only["only"] != 0], "only"),
                      "shift_test": M.shift_test(g), "same_bar_ic": float(g["impulse"].corr(g["z"], "spearman")), "next_bar_ic": float(g["impulse"].corr(g["y"], "spearman")),
                      "overlay": {k: overlays[ex][k] for k in ("beta", "t", "shrink", "n")}}
    return report, overlays


def long_test(wf: pd.DataFrame, votes: pd.DataFrame) -> dict:
    """Six months of Hong Kong headlines. The text model only sees headlines from before the test starts."""
    lines = long_headlines()
    cut = lines["ts"].min() + (lines["ts"].max() - lines["ts"].min()) * 0.4
    m = SentimentModel().fit(pd.concat([lines, votes], ignore_index=True), before=cut)
    d = F.sentiment_panel(wf[(wf["exchange"] == "HKEX") & (wf["known_at"] >= cut)], m.score(lines[lines["ts"] >= cut]))
    o = M.overlay_walk_forward(d, 20)
    return {"from": cut.isoformat(), "days": int(d["day"].nunique()), "headlines": int((lines["ts"] >= cut).sum()), "price_only": M.metrics(o, "base"),
            "with_sentiment": M.metrics(o, "combined"), "shift_test": M.shift_test(d), "same_bar_ic": float(d["impulse"].corr(d["z"], "spearman")),
            "next_bar_ic": float(d["impulse"].corr(d["y"], "spearman"))}


def run(collect_new: bool = True, full: bool = True, sources: set[str] | None = None) -> dict:
    now = datetime.now(UTC)
    posts, status = collect.collect(only=sources) if collect_new else (pd.read_pickle(collect.STORE), collect.last_status())
    px = prices.load(now)
    start = pd.Timestamp(now) - pd.Timedelta(days=LOOKBACK_DAYS)
    cov = collect.coverage(posts, start)

    votes = training_votes()
    scored = SentimentModel().fit(votes, before=start)
    text_report, scored = scored.report, scored.score(posts)
    panel = F.price_panel(px)
    wf = M.walk_forward(panel)
    usable = full_sources(scored, cov)
    ten_day, overlays = validate(wf, usable, start)

    panel = F.sentiment_panel(panel[panel["known_at"] >= panel["known_at"].max() - pd.Timedelta(days=30)], usable).combine_first(panel)
    summary, fc = snapshot.summarise(scored, now), snapshot.forecast(panel, wf, overlays)
    locked = ledger.lock(fc, summary, sorted(scored["source"].unique()))
    result = {"created_at": now.isoformat(), "status": status, "coverage": json.loads(cov.to_json(orient="records", date_format="iso")), "text_model": text_report,
              "summary": summary, "forecast": fc, "levels": snapshot.level_map(px, scored), "ten_day": ten_day, "locked": locked,
              "price_now": {c: px[c]["price"] for c in px}, "history": {a.code: history(px[a.code]["hourly"]) for a in ASSETS}}
    if full:
        result["base_model"] = {ex: {**M.metrics(g, "base"), "from": str(g["day"].min()), "to": str(g["day"].max()), "coverage_80": cover(g)} for ex, g in wf.groupby("exchange")}
        result["long_test"] = long_test(wf, votes)
        result["level_test"] = level_test(px)
    live = ledger.score(px)
    result["live"] = json.loads(live.to_json(orient="records", date_format="iso")) if len(live) else []
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf8")
    return result


def history(h: pd.DataFrame) -> list:
    d = h.tail(70)
    return [[str(t), float(c)] for t, c in zip(d["known_at"], d["close"], strict=True)]


def cover(g: pd.DataFrame) -> float:
    q = M.conformal(g, "base")
    ok = q.notna() & g["y"].notna()
    return float(((g["y"] - g["base"]).abs() <= q)[ok].mean())


def level_test(px: dict) -> dict:
    from .levels import check_levels

    t = [check_levels(px[a.code]["hourly"], every=8) for a in ASSETS]
    n, c = sum(x["touched"] for x in t), sum(x["control_touched"] for x in t)
    return {"touched": n, "held": sum(x["held"] * x["touched"] for x in t) / n, "control_touched": c, "control_held": sum(x["control_held"] * x["control_touched"] for x in t) / c}


def quick_forecast() -> str | None:
    """Refresh the free sources and prices, then lock the next bar. Light enough to run after every hourly close."""
    fresh, _ = collect.collect(days=1, only={"telegram", "aastocks"})
    now = datetime.now(UTC)
    px = prices.load(now)
    start = pd.Timestamp(now) - pd.Timedelta(days=LOOKBACK_DAYS)
    scored = SentimentModel().fit(training_votes(), before=start).score(fresh)
    panel = F.price_panel(px)
    wf = M.walk_forward(panel)
    usable = full_sources(scored, collect.coverage(scored, start))
    _, overlays = validate(wf, usable, start)
    panel = F.sentiment_panel(panel[panel["known_at"] >= panel["known_at"].max() - pd.Timedelta(days=30)], usable).combine_first(panel)
    return ledger.lock(snapshot.forecast(panel, wf, overlays), snapshot.summarise(scored, now), sorted(scored["source"].unique()))


__all__ = ["run", "quick_forecast", "EXCHANGES"]
