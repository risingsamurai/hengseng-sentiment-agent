"""Sentiment = trader slang rules + a small character n-gram model per language.

Korean     trained on the Korean translation of the Financial PhraseBank (labelled financial sentences, 3 classes).
Chinese    trained on AAStocks headlines, using how many investors voted them bullish or bearish. Voters lean bullish
           on almost everything (about two thirds), so the model learns "more or less bullish than usual".

Character n-grams need no word splitter, which matters for Korean endings and unspaced Cantonese.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from opencc import OpenCC
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from ..config import BY_CODE, CACHE
from . import lexicon
from .segment import focus

KO_URL = "https://raw.githubusercontent.com/ukairia777/finance_sentiment_corpus/main/finance_data.csv"
MIN_VOTES = 8
_s2t = OpenCC("s2t")


def normalise(text: str, exchange: str) -> str:
    text = re.sub(r"https?://\S+|@\w+", " ", text)
    if exchange == "HKEX":
        text = _s2t.convert(text)
    return re.sub(r"\d[\d.,]*", "0", re.sub(r"\s+", " ", text)).strip()


def _tfidf(**kw) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True, **kw)


def korean_labels() -> pd.DataFrame:
    path = CACHE / "ko_finance.csv"
    if not path.exists():
        path.write_bytes(requests.get(KO_URL, timeout=60).content)
    return pd.read_csv(path).dropna(subset=["kor_sentence"]).drop_duplicates("kor_sentence")


def vote_labels(posts: pd.DataFrame, before: datetime | None = None) -> pd.DataFrame:
    """Headlines with enough votes. Company names are masked so the model cannot learn that people simply like BYD."""
    d = posts[posts["source"] == "aastocks"].drop_duplicates("post_id")
    d = d[d["bull_votes"] + d["bear_votes"] >= MIN_VOTES]
    if before is not None:
        d = d[d["ts"] < before]
    n = d["bull_votes"] + d["bear_votes"]
    text = d["text"].map(lambda t: mask(normalise(t, "HKEX")))
    logit = np.log((d["bull_votes"] + 2) / (d["bear_votes"] + 1))
    return pd.DataFrame({"ts": d["ts"], "text": text, "y": logit - logit.median(), "w": np.sqrt(n.clip(upper=200)), "share": d["bull_votes"] / n}
                        ).drop_duplicates("text").sort_values("ts")


def mask(text: str) -> str:
    text = re.sub(r"[(（]0(?:\.HK)?[)）]", " ", text)
    for a in BY_CODE.values():
        if a.exchange == "HKEX":
            text = a.pattern.sub("某", text)
    return text


@dataclass
class SentimentModel:
    models: dict = field(default_factory=dict)
    scale: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)

    def fit(self, votes: pd.DataFrame, before: datetime | None = None) -> SentimentModel:
        ko = korean_labels()
        x, y = ko["kor_sentence"].map(lambda t: normalise(t, "KRX")), ko["labels"]
        clf = make_pipeline(_tfidf(), LogisticRegression(alpha=0.125, max_iter=2000, class_weight="balanced"))
        oof = cross_val_predict(clf, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        self.report["korean"] = {"n": len(ko), "accuracy": accuracy_score(y, oof), "macro_f1": f1_score(y, oof, average="macro"),
                                 "majority_accuracy": float(y.value_counts(normalize=True).iloc[0])}
        self.models["KRX"], self.scale["KRX"] = clf.fit(x, y), 1.0

        v = vote_labels(votes, before)
        cut = int(len(v) * 0.75)
        train, test = v.iloc[:cut], v.iloc[cut:]
        reg = make_pipeline(_tfidf(), Ridge(alpha=4))
        reg.fit(train["text"], train["y"], ridge__sample_weight=train["w"])
        pred = reg.predict(test["text"])
        rho, p = spearmanr(pred, test["share"])
        rules, _ = spearmanr([lexicon.score(t, "HKEX")[0] for t in test["text"]], test["share"])
        strong = (test["share"] - test["share"].median()).abs() > 0.1
        self.report["chinese"] = {"n": len(v), "n_test": len(test), "spearman": float(rho), "p": float(p), "rules_only_spearman": float(rules),
                                  "direction_accuracy_on_clear_votes": float(((pred > np.median(pred)) == (test["share"] > test["share"].median()))[strong].mean()),
                                  "n_clear": int(strong.sum()), "crowd_bull_share": float(v["share"].median())}
        reg.fit(v["text"], v["y"], ridge__sample_weight=v["w"])
        self.models["HKEX"], self.scale["HKEX"] = reg, float(np.std(reg.predict(v["text"]))) or 1.0
        return self

    def _learned(self, texts: list[str], exchange: str) -> np.ndarray:
        if not texts:
            return np.array([])
        m = self.models[exchange]
        if exchange == "KRX":
            p, c = m.predict_proba(texts), list(m.classes_)
            return p[:, c.index("positive")] - p[:, c.index("negative")]
        return np.tanh(m.predict([mask(t) for t in texts]) / (2 * self.scale[exchange]))

    def score(self, posts: pd.DataFrame) -> pd.DataFrame:
        """Add `focus`, `sentiment` (-1..1), `position`, `recap` and the two parts the score came from."""
        out = posts.copy()
        out["focus"] = [focus(t, BY_CODE[c], s) for t, c, s in zip(out["text"], out["ticker"], out["source"], strict=True)]
        for ex, idx in out.groupby("exchange").groups.items():
            raw = [_s2t.convert(t) if ex == "HKEX" else t for t in out.loc[idx, "focus"]]
            rules = [lexicon.score(t, ex) for t in raw]
            r, n = np.array([a for a, _ in rules]), np.array([b for _, b in rules])
            m = self._learned([normalise(t, ex) for t in raw], ex)
            forum = out.loc[idx, "source"].isin(["naver", "lihkg"]).to_numpy()
            # Forum slang never appears in the training text, so rules lead there. Without any cue, trust the model half.
            w = np.where(n == 0, 0.0, np.where(forum, 0.75, 0.5))
            out.loc[idx, "rules"], out.loc[idx, "learned"] = r, m
            out.loc[idx, "sentiment"] = np.clip(w * r + (1 - w) * m * np.where(n == 0, 0.5, 1.0), -1, 1)
            out.loc[idx, "cues"] = n
            out.loc[idx, "position"] = [lexicon.position(t, ex) if f else "" for t, f in zip(raw, forum, strict=True)]
            out.loc[idx, "recap"] = [lexicon.is_recap(t) for t in raw]
        return out
