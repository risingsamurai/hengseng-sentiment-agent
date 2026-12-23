"""Turn reports/result.json into one self-contained HTML page (no network, no libraries)."""

from __future__ import annotations

import json
from pathlib import Path

from .config import ASSETS, EXCHANGES, REPORTS

TEMPLATE = Path(__file__).with_name("report.html")


def build() -> Path:
    r = json.loads((REPORTS / "result.json").read_text(encoding="utf8"))
    r["assets"] = {a.code: {"name": a.name, "local": a.local_name, "exchange": a.exchange} for a in ASSETS}
    r["exchanges"] = {e.code: {"name": e.name, "currency": e.currency, "tz": e.tz} for e in EXCHANGES.values()}
    data = json.dumps(r, ensure_ascii=False).replace("<", "\\u003c")  # posts are untrusted text: never let them close the script tag
    out = REPORTS / "report.html"
    out.write_text(TEMPLATE.read_text(encoding="utf8").replace("__DATA__", data), encoding="utf8")
    return out
