"""News search with Exa, in the local language, limited to the look-back window."""

from __future__ import annotations

from datetime import UTC, datetime

from exa_py import Exa

from ..config import ASSETS, Budget, key
from .base import rows


def collect(since: datetime, budget: Budget) -> list[dict]:
    exa, out = Exa(key("EXA_API_KEY")), []
    for a in ASSETS:
        q = f"{a.local_name} 주가 뉴스 전망" if a.exchange == "KRX" else f"{a.local_name} 股價 消息 大行"
        res = exa.search(q, num_results=budget.exa_results_per_asset, category="news", start_published_date=since.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                         contents={"text": {"max_characters": 600}})
        out += parse(res.results, a.code, a.exchange, a.pattern)
    return out


def parse(results, code: str, exchange: str, pattern) -> list[dict]:
    out = []
    for r in results:
        if not r.published_date:
            continue
        ts = datetime.fromisoformat(r.published_date.replace("Z", "+00:00"))
        ts = ts if ts.tzinfo else ts.replace(tzinfo=UTC)
        if (ts.hour, ts.minute, ts.second) == (0, 0, 0):
            ts = ts.replace(hour=23, minute=59)  # date only: treat it as known at the end of that day, never earlier
        ts = min(ts, datetime.now(UTC))  # we have read it, so it cannot be from later than now
        text = f"{r.title or ''}\n{r.text or ''}"
        if pattern.search(text):
            out += rows(exchange, text, ts, only=code, source="exa", kind="news", post_id=r.url, url=r.url)
    return out
