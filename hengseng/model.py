"""Forecast the next hourly bar, and test the forecast the way it would really have been used.

Two layers:
  1. a price-only model, trained on about two years of hourly bars, refit monthly on past data only;
  2. a small sentiment adjustment fitted on what layer 1 got wrong, shrunk hard because ten days is little data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import PRICE_FEATURES, SENTIMENT_FEATURES

EMBARGO = pd.Timedelta(days=1)
CONFORMAL_LEVEL = 0.80


def _ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=300))


def _trees():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=120, min_samples_leaf=200, l2_regularization=50, random_state=0)


class Base:
    """Average of a linear model and shallow trees, pooled over the stocks of one exchange."""

    def fit(self, d: pd.DataFrame) -> Base:
        d = d.dropna(subset=[*PRICE_FEATURES, "y"])
        self.m = [m().fit(d[PRICE_FEATURES], d["y"]) for m in (_ridge, _trees)]
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(d[PRICE_FEATURES]) for m in self.m], axis=0)


def walk_forward(panel: pd.DataFrame, min_train_days: int = 180) -> pd.DataFrame:
    """Out-of-sample base forecasts. Each month is predicted by a model that saw no outcome from the day before it onwards."""
    out = []
    for _, d in panel.groupby("exchange"):
        d = d.dropna(subset=PRICE_FEATURES).sort_values("known_at")
        start = d["known_at"].min() + pd.Timedelta(days=min_train_days)
        edges = [*pd.date_range(start.normalize(), d["known_at"].max(), freq="30D"), d["known_at"].max() + pd.Timedelta(seconds=1)]
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            test = d[(d["known_at"] >= a) & (d["known_at"] < b)]
            train = d[d["label_at"] < a - EMBARGO]
            if len(test):
                out.append(test.assign(base=Base().fit(train).predict(test)))
    return pd.concat(out).sort_values(["ticker", "known_at"])


def day_bootstrap(values: pd.Series, days: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for a mean, resampling whole days because bars on the same day move together."""
    g = pd.DataFrame({"v": values.to_numpy(float), "d": days.to_numpy()}).groupby("d")["v"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    m = g[i, 0].sum(1) / g[i, 1].sum(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def metrics(d: pd.DataFrame, col: str) -> dict:
    d = d.dropna(subset=["y", col])
    d = d[d["r_next"] != 0]
    if len(d) < 20:
        return {"n": len(d)}
    hit = (np.sign(d[col]) == np.sign(d["r_next"])).astype(float)
    err, err0 = (d["y"] - d[col]) ** 2, d["y"] ** 2
    ic = spearmanr(d[col], d["y"])[0] if d[col].std() > 0 else 0.0
    return {"n": len(d), "accuracy": float(hit.mean()), "accuracy_ci": day_bootstrap(hit, d["day"]), "ic": float(ic),
            "r2_vs_random_walk": float(1 - err.sum() / err0.sum()), "always_up_accuracy": float((d["r_next"] > 0).mean())}


def fit_overlay(d: pd.DataFrame, target: str = "resid", ridge: float = 1.0) -> dict:
    """One combined sentiment signal and one slope. The slope is pulled to zero unless its own day-clustered t-value earns it.

    shrink = max(0, 1 - 1/t^2) is the positive-part James-Stein rule: no evidence, no adjustment.
    """
    x = d[SENTIMENT_FEATURES].fillna(0)
    sd = x.std().replace(0, np.nan)
    z = (x / sd).fillna(0).clip(-4, 4).mean(axis=1)
    y = d[target]
    ok = y.notna() & (z != 0)
    if ok.sum() < 15:
        return {"beta": 0.0, "sd": sd.fillna(1.0).to_dict(), "t": 0.0, "shrink": 0.0, "n": int(ok.sum())}
    zz, yy = z[ok].to_numpy(), y[ok].to_numpy()
    beta = (zz * yy).sum() / ((zz**2).sum() + ridge)
    score = pd.Series(zz * (yy - beta * zz)).groupby(d.loc[ok, "day"].to_numpy()).sum()
    se = np.sqrt((score**2).sum() * len(score) / max(len(score) - 1, 1)) / (zz**2).sum()
    t = beta / se if se > 0 else 0.0
    return {"beta": float(beta), "sd": sd.fillna(1.0).to_dict(), "t": float(t), "shrink": float(max(0.0, 1 - 1 / t**2)) if t else 0.0, "n": int(ok.sum())}


def signal(d: pd.DataFrame, sd: dict) -> pd.Series:
    return (d[SENTIMENT_FEATURES].fillna(0) / pd.Series(sd)).clip(-4, 4).mean(axis=1)


def overlay_walk_forward(d: pd.DataFrame, warmup_days: int = 4) -> pd.DataFrame:
    """Each day's adjustment is fitted on earlier days only."""
    d = d.sort_values("known_at").assign(resid=lambda x: x["y"] - x["base"])
    out = []
    for _, g in d.groupby("exchange"):
        days = sorted(g["day"].unique())
        for day in days[warmup_days:]:
            test = g[g["day"] == day]
            f = fit_overlay(g[g["label_at"] <= test["known_at"].min()])  # outcomes already known at the first bar of the day
            s = signal(test, f["sd"])
            out.append(test.assign(signal=s, overlay=f["beta"] * f["shrink"] * s))
    r = pd.concat(out)
    return r.assign(combined=r["base"] + r["overlay"])


def shift_test(d: pd.DataFrame, n: int = 500, seed: int = 0) -> dict:
    """Does the timing of sentiment matter? Slide each stock's sentiment by whole days and compare the link with returns.

    Sliding keeps the shape of the sentiment series and of the returns, and breaks only the match between them.
    """
    d = d.dropna(subset=["y", "base"]).sort_values(["ticker", "known_at"])
    sd = d[SENTIMENT_FEATURES].std().replace(0, 1).to_dict()
    d = d.assign(s=signal(d, sd), e=d["y"] - d["base"])
    groups = [(g["s"].to_numpy(), g["e"].to_numpy(), np.flatnonzero(np.r_[True, g["day"].to_numpy()[1:] != g["day"].to_numpy()[:-1]]))
              for _, g in d.groupby("ticker")]
    real = spearmanr(d["s"], d["e"])[0]
    rng, e = np.random.default_rng(seed), np.concatenate([g[1] for g in groups])
    n_days = min(len(g[2]) for g in groups)
    if n_days < 4 or not np.isfinite(real):
        return {"ic": float(real) if np.isfinite(real) else 0.0, "p": None, "p_floor": None, "n": len(d)}
    slides = np.arange(1, n_days)  # the same slide for every stock keeps market-wide days together
    if len(slides) > n:
        slides = rng.choice(slides, n, replace=False)
    null = []
    for k in slides:
        null.append(spearmanr(np.concatenate([np.roll(s, st[k]) for s, _, st in groups]), e)[0])
    # With few days there are few distinct slides, so p cannot go below 1 / (slides + 1). Reported, so nobody over-reads it.
    return {"ic": float(real), "p": float((1 + np.sum(np.abs(null) >= abs(real))) / (len(slides) + 1)), "p_floor": 1 / (len(slides) + 1), "n": len(d), "days": n_days}


def conformal(d: pd.DataFrame, col: str, level: float = CONFORMAL_LEVEL, window: int = 400) -> pd.Series:
    """Half-width, in volatility units, that covered `level` of recent errors. Uses only outcomes known at the time."""
    err = (d["y"] - d[col]).abs()
    return err.groupby(d["ticker"]).transform(lambda s: s.shift(1).rolling(window, min_periods=100).quantile(level))


def prob_up(mu: np.ndarray | float, sigma_e: float) -> np.ndarray | float:
    return norm.cdf(np.asarray(mu) / sigma_e)
