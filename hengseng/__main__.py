"""Command line: python -m hengseng run | live | score | report"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta

from . import agent, ledger, live, prices


def main() -> None:
    p = argparse.ArgumentParser(prog="hengseng", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="collect, validate, forecast, lock and write the report")
    r.add_argument("--no-collect", action="store_true", help="reuse the posts already stored")
    r.add_argument("--sources", help="refresh only these, for example telegram,aastocks,exa")
    r.add_argument("--fast", action="store_true", help="skip the two slow long-history tests")
    lv = sub.add_parser("live", help="lock a forecast after every hourly close")
    lv.add_argument("--hours", type=float, default=8)
    sub.add_parser("score", help="compare locked forecasts with what happened")
    sub.add_parser("report", help="rebuild the HTML report from the last result")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if a.cmd == "run":
        from . import report

        agent.run(collect_new=not a.no_collect, full=not a.fast, sources=set(a.sources.split(",")) if a.sources else None)
        print("Report:", report.build())
    elif a.cmd == "live":
        live.loop(datetime.now(UTC) + timedelta(hours=a.hours))
    elif a.cmd == "score":
        s = ledger.score(prices.load())
        print("No locked forecast has an outcome yet." if s.empty else s.drop(columns=["err_model", "err_no_change"]).to_string(index=False))
    else:
        from . import report

        print("Report:", report.build())


if __name__ == "__main__":
    main()
