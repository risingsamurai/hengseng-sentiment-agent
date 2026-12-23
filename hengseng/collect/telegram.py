"""Public Telegram channels, read from the t.me/s web preview (no login, no API key)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests
from bs4 import BeautifulSoup

from ..config import TELEGRAM, USER_AGENT
from .base import anon, count, rows


def parse(html: str, exchange: str) -> tuple[list[dict], int | None, datetime | None]:
    """Return rows, the oldest message id on the page, and its time."""
    soup = BeautifulSoup(html, "html.parser")
    subs = next((c.select_one(".counter_value").get_text() for c in soup.select(".tgme_channel_info_counter")
                 if "subscriber" in c.get_text()), None)
    out, oldest, oldest_ts = [], None, None
    for m in soup.select(".tgme_widget_message[data-post]"):
        post, t = m["data-post"], m.select_one("time[datetime]")
        if not t:
            continue
        ts, mid = datetime.fromisoformat(t["datetime"]), int(post.rsplit("/", 1)[1])
        if oldest is None or mid < oldest:
            oldest, oldest_ts = mid, ts
        body = m.select_one(".js-message_text")
        if not body:
            continue
        for br in body.find_all("br"):
            br.replace_with("\n")
        views = m.select_one(".tgme_widget_message_views")
        likes = sum(c for c in (count(r.get_text()) for r in m.select(".tgme_reaction")) if c == c)
        out += rows(exchange, body.get_text(), ts, source="telegram", post_id=post, url=f"https://t.me/{post}",
                    author=anon(post.split("/")[0]), followers=count(subs), views=count(views.get_text()) if views else None, likes=likes)
    return out, oldest, oldest_ts


def channel(name: str, exchange: str, since: datetime, max_pages: int = 150) -> list[dict]:
    out, before, s = [], None, requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    for _ in range(max_pages):
        for attempt in range(3):
            try:
                r = s.get(f"https://t.me/s/{name}", params={"before": before} if before else None, timeout=20)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    return out
                time.sleep(2 * (attempt + 1))
        got, oldest, oldest_ts = parse(r.text, exchange)
        out += [g for g in got if g["ts"] >= since]
        if oldest is None or oldest == before or oldest_ts < since:
            break
        before = oldest
        time.sleep(0.4)
    return out


def collect(since: datetime) -> list[dict]:
    jobs = [(c, ex) for ex, cs in TELEGRAM.items() for c in cs]
    with ThreadPoolExecutor(6) as pool:
        return [r for part in pool.map(lambda j: channel(j[0], j[1], since), jobs) for r in part]
