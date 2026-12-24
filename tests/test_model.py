import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from hengseng import features as F
from hengseng import ledger
from hengseng import model as M
from hengseng.config import EXCHANGES
from hengseng.prices import add_korean_close, clean_hourly


def bars(days=40, seed=0, ex="KRX"):
    rng, slots = np.random.default_rng(seed), ["09:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00"]
    out, p = [], 100.0
    for d in pd.bdate_range("2026-09-01", periods=days):
        for s in slots:
            o, p = p, p * np.exp(rng.normal(0, 0.005))
            ts = pd.Timestamp(f"{d.date()} {s}", tz="Asia/Seoul").tz_convert("UTC")
            out.append({"ts": ts, "known_at": ts + pd.Timedelta(hours=1), "slot": s, "day": str(d.date()), "open": o, "high": max(o, p), "low": min(o, p), "close": p, "volume": 1000.0})
    return pd.DataFrame(out)


def panel(h):
    return F._one(h, h.set_index("ts")["close"]).assign(ticker="005930", exchange="KRX")


def post(ts, s=1.0, text="가"):
    return {"ts": ts, "ticker": "005930", "sentiment": s, "focus": text, "source": "naver", "followers": np.nan, "recap": False, "n_tickers": 1, "holder": None}


def test_changing_the_future_never_changes_past_features():
    h = bars()
    k = 200
    changed = h.copy()
    changed.loc[k + 1:, ["open", "high", "low", "close"]] *= 1.3
    changed.loc[k + 1:, "volume"] *= 9
    a, b = panel(h).iloc[: k + 1], panel(changed).iloc[: k + 1]
    pd.testing.assert_frame_equal(a[F.PRICE_FEATURES + ["sigma_next"]], b[F.PRICE_FEATURES + ["sigma_next"]])


def test_a_half_day_does_not_break_the_next_forecast():
    h = bars()
    last = h["day"].iloc[-1]
    h = h[(h["day"] != last) | h["slot"].isin(["09:00", "10:00", "11:00"])].reset_index(drop=True)
    h.loc[h.index[-1], "slot"] = F.HALF_DAY
    p = panel(h)
    assert p[F.PRICE_FEATURES + ["sigma_next"]].iloc[-2:].notna().all().all()
    assert np.isfinite(p["y"].iloc[-2])
    assert p["next_slot"].iloc[-1] == "09:00"


def test_a_post_counts_only_from_the_bar_that_closes_after_it():
    p = panel(bars())
    t = p["known_at"].iloc[150]
    late = F.sentiment_panel(p, pd.DataFrame([post(t - pd.Timedelta(minutes=1))]))
    early = F.sentiment_panel(p, pd.DataFrame([post(t - pd.Timedelta(minutes=30))]))
    assert late["impulse"].iloc[150] == 0
    assert late["impulse"].iloc[151] > 0
    assert early["impulse"].iloc[150] > 0
    assert (early["level"].iloc[:150] == 0).all()


def test_forwarded_copies_count_once():
    t = pd.Timestamp("2026-09-20", tz="UTC")
    d = F.dedupe(pd.DataFrame([post(t, text="같은 뉴스"), post(t + pd.Timedelta(hours=1), text="같은 뉴스")]))
    assert len(d) == 1
    assert d["ts"].iloc[0] == t


def test_target_is_the_next_bar():
    p = panel(bars())
    assert p["r_next"].iloc[100] == pytest.approx(np.log(p["close"].iloc[101] / p["close"].iloc[100]))
    assert p["label_at"].iloc[100] == p["known_at"].iloc[101]


def test_overlay_finds_a_planted_signal_and_ignores_noise():
    rng, n = np.random.default_rng(1), 1500
    s = rng.normal(size=n)
    d = pd.DataFrame({"impulse": s, "surprise": s, "attention_dir": s, "day": [str(i // 35) for i in range(n)]})
    real = M.fit_overlay(d.assign(resid=0.3 * s + rng.normal(size=n)))
    assert real["beta"] * real["shrink"] == pytest.approx(0.3, abs=0.06)
    weak = [M.fit_overlay(d.assign(resid=rng.normal(size=n))) for _ in range(40)]
    assert np.mean([abs(w["beta"] * w["shrink"]) for w in weak]) < 0.02


def test_shift_test_reports_its_own_limit():
    p = F.sentiment_panel(panel(bars(40)), pd.DataFrame([post(pd.Timestamp("2026-10-20 02:00", tz="UTC"))])).assign(base=0.0)
    r = M.shift_test(p.tail(56))
    assert r["p_floor"] == pytest.approx(1 / 8)
    assert r["p"] >= r["p_floor"]


def test_unfinished_and_delayed_bars_are_dropped():
    df = bars(2)[["ts", "open", "high", "low", "close", "volume"]]
    now = datetime(2026, 9, 2, 1, 10, tzinfo=UTC)  # ten minutes after a close, but quotes are delayed by twenty
    out = clean_hourly(df, EXCHANGES["KRX"], now)
    assert out["ts"].max() < pd.Timestamp("2026-09-02 00:00", tz="UTC")


def test_korean_closing_bar_is_rebuilt():
    h = bars(3)
    h = h[h["slot"] != "15:00"]
    daily = pd.DataFrame({"ts": [pd.Timestamp(f"{d} 09:00", tz="Asia/Seoul").tz_convert("UTC") for d in h["day"].unique()], "close": [1.0, 2.0, 3.0]})
    out = add_korean_close(h, daily, EXCHANGES["KRX"])
    assert out.groupby("day")["close"].last().tolist() == [1.0, 2.0, 3.0]


def test_ledger_detects_edits(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "DIR", tmp_path)
    f = {"005930": {"bar_known_at": "2026-12-23T06:30:00+00:00", "price": 1}}
    s = {"005930": {"direction": "Bullish", "sentiment": 0.2}}
    name = ledger.lock(f, s, ["naver"])
    assert ledger.lock(f, s, ["naver"]) is None  # the same bar cannot be forecast twice
    assert len(ledger.load()) == 1
    path = tmp_path / name
    b = json.loads(path.read_text(encoding="utf8"))
    b["forecasts"]["005930"]["price"] = 2
    path.write_text(json.dumps(b), encoding="utf8")
    with pytest.raises(ValueError, match="changed after"):
        ledger.load()
