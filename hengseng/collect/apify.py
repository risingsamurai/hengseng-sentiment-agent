"""Naver Finance boards and LIHKG through Apify actors. Every run has a hard spending cap."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from apify_client import ApifyClient

from ..config import APIFY_ACTORS, ASSETS, RAW, Asset, Budget, key
from .base import anon, rows, tickers_in

log = logging.getLogger("hengseng")
SEOUL, HK = ZoneInfo("Asia/Seoul"), ZoneInfo("Asia/Hong_Kong")


def run_actor(name: str, run_input: dict, max_usd: float) -> tuple[list[dict], dict]:
    client = ApifyClient(key("APIFY_TOKEN"))
    run = client.actor(APIFY_ACTORS[name]).call(run_input=run_input, max_total_charge_usd=Decimal(str(round(max_usd, 2))), logger=None)
    if run is None:
        raise RuntimeError(f"{APIFY_ACTORS[name]} did not finish")
    items = list(client.dataset(run.default_dataset_id).iterate_items())
    RAW.mkdir(parents=True, exist_ok=True)  # paid data is kept as received, so a parsing problem never means paying twice
    (RAW / f"apify_{name}_{run.id}.json").write_text(json.dumps(items, ensure_ascii=False, default=str), encoding="utf8")
    info = {"actor": APIFY_ACTORS[name], "run_id": run.id, "status": str(run.status), "items": len(items), "input": run_input}
    log.info("%s: %s, %d items", info["actor"], info["status"], len(items))
    return items, info


def _time(v, tz: ZoneInfo) -> datetime | None:
    if v in (None, ""):
        return None
    if isinstance(v, int | float) or str(v).isdigit():
        v = float(v)
        return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, UTC)
    try:
        t = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        log.warning("unreadable time %r", v)
        return None
    return t if t.tzinfo else t.replace(tzinfo=tz)


def parse_naver(items: list[dict]) -> list[dict]:
    out = []
    for i in items:
        ts = _time(i.get("writtenAt"), SEOUL)
        if i.get("type", "post") != "post" or not ts or i.get("isCleanbotPassed") is False:  # Naver's own spam and abuse filter
            continue
        text = "\n".join(dict.fromkeys(filter(None, [i.get("title"), i.get("text")])))
        out += rows("KRX", text, ts, only=str(i["stockCode"]), source="naver", post_id=str(i["postId"]), url=i.get("url"),
                    author=anon(i.get("authorProfileId") or i.get("author")), views=i.get("views"), likes=i.get("likes"),
                    dislikes=i.get("dislikes"), holder=i.get("isHolderVerified"))
    return out


def naver(since: datetime, budget: Budget) -> tuple[list[dict], list[dict]]:
    codes = [a.code for a in ASSETS if a.exchange == "KRX"]
    items, info = run_actor("naver", {"stocks": codes, "dateFrom": since.astimezone(SEOUL).strftime("%Y-%m-%d"),
                                      "maxResults": budget.naver_posts_per_stock}, budget.naver_max_usd)
    return parse_naver(items), [info]


def parse_lihkg(items: list[dict], topics: dict[str, list[Asset]] | None = None) -> list[dict]:
    """Replies such as "撈唔撈好？" rarely repeat the stock name, so a reply inherits the stock its thread title is about."""
    topics, out = dict(topics or {}), []
    for i in items:
        if i.get("title"):
            topics.setdefault(str(i.get("thread_id")), tickers_in(i["title"], "HKEX"))
    for i in items:
        thread, text = str(i.get("thread_id")), i.get("own_text") or i.get("text") or ""
        ts = _time(i.get("created_at"), HK)
        reply = i.get("reply_id")
        text = text if reply else "\n".join(dict.fromkeys(filter(None, [i.get("title"), text])))
        about = tickers_in(text, "HKEX") or topics.get(thread, [])
        if not ts or not text.strip() or not about:
            continue
        for a in about:
            r = rows("HKEX", text, ts, only=a.code, source="lihkg", post_id=f"{thread}-{reply or 0}", url=i.get("thread_url") or f"https://lihkg.com/thread/{thread}",
                     author=anon(i.get("author")), likes=i.get("like_count"), dislikes=i.get("dislike_count"))
            out += [x | {"n_tickers": len(about)} for x in r]
    return out


def lihkg(since: datetime, budget: Budget) -> tuple[list[dict], list[dict]]:
    hk = [a for a in ASSETS if a.exchange == "HKEX"]
    days = max(1, (datetime.now(UTC) - since).days)
    found, i1 = run_actor("lihkg", {"mode": "search", "keywords": [k for a in hk for k in a.search], "order": "desc_reply_time",
                                    "dateFrom": f"{days}d", "maxItems": budget.lihkg_threads_per_keyword}, budget.lihkg_max_usd * 0.25)
    topics = {str(t["thread_id"]): a for t in found if (a := tickers_in(t.get("title") or "", "HKEX"))}
    busiest = sorted((t for t in found if str(t["thread_id"]) in topics), key=lambda t: -(t.get("reply_count") or 0))
    ids = list(dict.fromkeys(str(t["thread_id"]) for t in busiest))[:budget.lihkg_threads_opened]
    if not ids:
        return parse_lihkg(found, topics), [i1]
    full, i2 = run_actor("lihkg", {"mode": "thread", "threadIds": ids, "maxItems": len(ids), "maxReplies": budget.lihkg_replies_per_thread},
                         budget.lihkg_max_usd * 0.75)
    return [r for r in parse_lihkg(found + full, topics) if r["ts"] >= since], [i1, i2]
