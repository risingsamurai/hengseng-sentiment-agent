"""Find the part of a post that is really about one stock.

Half of the Telegram posts are digests that mention twenty companies. Scoring the whole post would give Tencent the
sentiment of a story about steel, so we keep only the clause around each mention.
"""

from __future__ import annotations

import re

from ..config import Asset

SENTENCE = re.compile(r"[\n。！？!?；;•▶✅📌]+|(?<=[다요음함됨])\.\s+|(?<=[a-z])\.\s+")
CLAUSE = re.compile(r"[，,、](?!\d)")
SINGLE_STOCK_SOURCES = {"naver", "lihkg", "aastocks", "exa"}


def focus(text: str, asset: Asset, source: str) -> str:
    if source in SINGLE_STOCK_SOURCES:
        return text.strip()[:1500]
    keep = []
    for s in SENTENCE.split(text):
        if not asset.pattern.search(asset.excluded.sub(" ", s) if asset.excluded else s):
            continue
        parts = CLAUSE.split(s)
        if len(s) > 60 and len(parts) > 2:  # a list such as "NIO -6%, Alibaba -2.7%, Tencent -1.4%"
            hit = [i for i, p in enumerate(parts) if asset.pattern.search(p)]
            wanted = sorted({j for i in hit for j in (i, i + 1) if j < len(parts) and (j == i or not re.search(r"\d%", parts[i]))})
            s = "，".join(parts[j] for j in wanted)
        keep.append(s.strip())
    return "\n".join(keep)[:1500]
