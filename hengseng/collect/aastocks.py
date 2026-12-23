"""AAStocks stock news. Each headline carries how many investors voted it bullish (利好) or bearish (利淡).

The votes are used in two ways only: as labels to train and check the Chinese sentiment model, and in the
"right now" snapshot. They are totals at the time we look, so they never enter the price backtest.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from ..config import ASSETS, USER_AGENT
from .base import count, rows

HK = ZoneInfo("Asia/Hong_Kong")
PAGE = "http://www.aastocks.com/tc/stocks/analysis/stock-aafn/{code}/0/hk-stock-news/1"
FEED = "http://www.aastocks.com/tc/resources/datafeed/getmorenews.ashx"


def parse_feed(items: list[dict], code: str) -> list[dict]:
    out = []
    for n in items:
        ts = datetime.strptime(n["dt"], "%Y/%m/%d %H:%M").replace(tzinfo=HK)
        out += rows("HKEX", n["h"], ts, only=code, source="aastocks", kind="news", post_id=n["id"],
                    url=f"http://www.aastocks.com/tc/stocks/analysis/stock-aafn-con/{code.zfill(5)}/{n['s']}/{n['id']}/hk-stock-news",
                    likes=count(n.get("rcnt")), bull_votes=count(n.get("bucnt")), bear_votes=count(n.get("becnt")))
    return out


def stock(code: str, since: datetime, max_pages: int = 60) -> list[dict]:
    s, url = requests.Session(), PAGE.format(code=code.zfill(5))
    s.headers["User-Agent"] = USER_AGENT
    try:
        m = re.search(r'param = (\{"cat".*?\})', s.get(url, timeout=25).text, re.S)
    except requests.RequestException:
        return []
    if not m:
        return []
    # Start the feed from the top by asking for everything older than "now".
    param, out, seen = json.loads(m[1]) | {"newstime": "9999999999", "newsid": ""}, [], set()
    for _ in range(max_pages):
        for attempt in range(3):
            try:
                items = s.get(FEED, params=param, headers={"Referer": url, "X-Requested-With": "XMLHttpRequest"}, timeout=25).json()
                break
            except (requests.RequestException, ValueError):
                items = None
                time.sleep(2 * (attempt + 1))
        items = [i for i in items if i["id"] not in seen] if isinstance(items, list) else []
        if not items:
            break
        seen |= {i["id"] for i in items}
        got = parse_feed(items, code)
        out += [g for g in got if g["ts"] >= since]
        if min(g["ts"] for g in got) < since:
            break
        # The feed cannot page from ids that start with a dot, so continue from the last normal one.
        anchor = next((i for i in reversed(items) if not i["id"].startswith(".")), None)
        if anchor is None:
            break
        param |= {"newstime": anchor["dtd"], "newsid": anchor["id"]}
        time.sleep(0.4)
    return out


def collect(since: datetime, max_pages: int = 60) -> list[dict]:
    hk = [a for a in ASSETS if a.exchange == "HKEX"]
    with ThreadPoolExecutor(5) as pool:
        return [r for part in pool.map(lambda a: stock(a.code, since, max_pages), hk) for r in part]
