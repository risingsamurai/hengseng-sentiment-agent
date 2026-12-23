"""The state of each stock right now: what people say, what they hold, where the price may stall, and the next-bar forecast."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from . import features as F
from . import levels
from . import model as M
from .config import ASSETS, LOOKBACK_DAYS
from .text.lexicon import SIDE

FORUMS = {"naver", "lihkg"}
MIN_POSITION_POSTS = 5
BULL = 0.08


def direction(s: float) -> str:
    return "Bullish" if s > BULL else "Bearish" if s < -BULL else "Neutral"


def engagement(p: pd.DataFrame) -> np.ndarray:
    """For the picture of today, views and likes may be used: we are not pretending to know them earlier."""
    votes = p[["likes", "dislikes", "bull_votes", "bear_votes"]].fillna(0).sum(axis=1)
    return F.weights(p) * (1 + np.log10(1 + p["views"].fillna(0)) / 4 + np.log10(1 + votes) / 2)


def positions(p: pd.DataFrame) -> dict | None:
    f = p[p["source"].isin(FORUMS)]
    said = f[f["position"] != ""]
    if len(said) < MIN_POSITION_POSTS:
        return None
    share = said["position"].value_counts(normalize=True)
    net = float(sum(share.get(k, 0) * v for k, v in SIDE.items()))
    top = share.index[0]
    text = {"trapped": "Long and stuck", "holding": "Long, holding", "buying": "Buying", "sold": "Selling out", "short": "Short", "watching": "Waiting"}[top]
    out = {"label": text, "net_long": net, "n": int(len(said)), "of": int(len(f)), "share": {k: float(v) for k, v in share.items()}}
    known = f[f["holder"].notna()]
    h, o = known[known["holder"] == True], known[known["holder"] == False]  # noqa: E712
    if len(h) >= 10 and len(o) >= 10:
        out["holders"] = {"n": len(h), "sentiment": float(h["sentiment"].mean())}
        out["others"] = {"n": len(o), "sentiment": float(o["sentiment"].mean())}
    return out


def summarise(posts: pd.DataFrame, now: datetime) -> dict[str, dict]:
    out = {}
    w = posts[(posts["ts"] >= now - pd.Timedelta(days=LOOKBACK_DAYS)) & (posts["ts"] <= now)]
    unique = F.dedupe(w)
    for a in ASSETS:
        p, u = w[w["ticker"] == a.code], unique[unique["ticker"] == a.code]
        social, news = p[p["kind"] == "social"], p[p["kind"] == "news"]
        if len(u):
            k = engagement(u) * 0.5 ** ((now - u["ts"]).dt.total_seconds() / 86400 / 3)  # three-day half-life
            score = float((k * u["sentiment"]).sum() / (k.sum() + 1.0))
        else:
            score = 0.0
        last = p[p["ts"] >= now - pd.Timedelta(hours=24)]
        votes = news[["bull_votes", "bear_votes"]].sum() if len(news) else pd.Series({"bull_votes": 0, "bear_votes": 0})
        total = float(votes.sum())
        top = u.assign(k=engagement(u) * u["sentiment"].abs()).sort_values("k", ascending=False).head(3) if len(u) else u
        out[a.code] = {
            "sentiment": score, "direction": direction(score), "mentions": int(social["post_id"].nunique()), "news": int(news["post_id"].nunique()),
            "mentions_24h": int(last["post_id"].nunique()), "by_source": {s: int(n) for s, n in p.groupby("source")["post_id"].nunique().items()},
            "bull_share": float((u["sentiment"] > BULL).mean()) if len(u) else None, "bear_share": float((u["sentiment"] < -BULL).mean()) if len(u) else None,
            "vote_bull_share": float(votes["bull_votes"] / total) if total >= 20 else None, "votes": int(total), "position": positions(p),
            "daily": [{"day": str(d.date()), "n": int(len(g)), "sentiment": float(g["sentiment"].mean())} for d, g in u.set_index("ts").groupby(pd.Grouper(freq="D")) if len(g)],
            "examples": [{"text": r.focus[:220], "sentiment": float(r.sentiment), "source": r.source, "url": r.url, "ts": r.ts.isoformat()} for r in top.itertuples()],
        }
    return out


def round_tick(p: float, exchange: str) -> float:
    if exchange == "KRX":
        t = 100 if p < 200_000 else 500 if p < 500_000 else 1000
    else:
        t = 0.02 if p < 50 else 0.05 if p < 100 else 0.1 if p < 200 else 0.2
    return round(round(p / t) * t, 2)


def forecast(panel: pd.DataFrame, wf: pd.DataFrame, overlays: dict[str, dict]) -> dict[str, dict]:
    """Predict the first bar whose close is not known yet."""
    out = {}
    for ex, d in panel.groupby("exchange"):
        base, ov = M.Base().fit(d), overlays[ex]
        now = d.sort_values("known_at").groupby("ticker").tail(1).dropna(subset=F.PRICE_FEATURES)
        mu0, sig = base.predict(now), M.signal(now, ov["sd"])
        mu = mu0 + ov["beta"] * ov["shrink"] * sig.to_numpy()
        past = wf[wf["exchange"] == ex].dropna(subset=["y"])
        for i, r in enumerate(now.itertuples()):
            e = (past[past["ticker"] == r.ticker]["y"] - past[past["ticker"] == r.ticker]["base"]).tail(400)
            q, sd = float(e.abs().quantile(M.CONFORMAL_LEVEL)), float(e.std())
            up = float(M.prob_up(mu[i], sd))
            px = [r.close * float(np.exp((mu[i] + k) * r.sigma_next)) for k in (0, -q, q)]
            out[r.ticker] = {
                "bar_known_at": r.known_at.isoformat(), "last_close": float(r.close), "next_slot": r.next_slot, "overnight": bool(r.overnight),
                "mu_price_only": float(mu0[i]), "mu_sentiment": float(mu[i] - mu0[i]), "sentiment_signal": float(sig.iloc[i]), "sigma": float(r.sigma_next),
                "price": round_tick(px[0], ex), "low": round_tick(px[1], ex), "high": round_tick(px[2], ex), "raw_price": px[0], "prob_up": up,
                "direction": "Up" if mu[i] > 0 else "Down", "confidence": "Low" if abs(up - 0.5) < 0.02 else "Medium" if abs(up - 0.5) < 0.05 else "High",
            }
    return out


def level_map(prices: dict, posts: pd.DataFrame) -> dict[str, dict]:
    return {a.code: levels.levels_for(a.code, prices[a.code]["hourly"], posts) for a in ASSETS}
