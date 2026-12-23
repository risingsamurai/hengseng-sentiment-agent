"""Everything you may want to change: assets, their local nicknames, sources and limits."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RAW, CACHE, REPORTS = ROOT / "data" / "raw", ROOT / "data" / "cache", ROOT / "reports"
load_dotenv(ROOT / ".env")

LOOKBACK_DAYS = 10
USER_AGENT = "Mozilla/5.0 (compatible; hengseng-research/1.0)"


def key(name: str) -> str:
    return os.environ.get(name, "").strip()


@dataclass(frozen=True)
class Exchange:
    code: str
    name: str
    tz: str
    index: str  # Yahoo symbol of the market index
    currency: str
    bar_opens: tuple[str, ...]  # local start time Yahoo gives each hourly bar


@dataclass(frozen=True)
class Asset:
    code: str  # local exchange code
    yahoo: str
    exchange: str
    name: str
    local_name: str
    aliases: str  # regex of names, nicknames and safe code forms
    exclude: str = ""  # regex of look-alikes that are a different company or thing
    search: tuple[str, ...] = ()  # keywords for forum search
    crowd_unit: str = ""  # nickname used in price slang, e.g. "만전자" in "20만전자"

    @property
    def pattern(self) -> re.Pattern[str]:
        return _compile(self.aliases)

    @property
    def excluded(self) -> re.Pattern[str] | None:
        return _compile(self.exclude) if self.exclude else None


_cache: dict[str, re.Pattern[str]] = {}


def _compile(p: str) -> re.Pattern[str]:
    if p not in _cache:
        _cache[p] = re.compile(p, re.I)
    return _cache[p]


def _hk_code(code: str) -> str:
    """Match 700 only when it is clearly a ticker: 0700, 00700, 700.HK, #700, $700 or (700)."""
    n = code.lstrip("0")
    return rf"(?<![\d.])0{{1,2}}{n}(?![\d.]*\d)|(?<!\d){n}\.HK|[#$＃＄]0*{n}(?!\d)|[(（]0*{n}[)）]"


EXCHANGES = {
    "HKEX": Exchange("HKEX", "Hong Kong", "Asia/Hong_Kong", "^HSI", "HKD",
                     ("09:30", "10:30", "11:30", "12:06", "12:30", "13:30", "14:30", "15:30")),
    "KRX": Exchange("KRX", "Korea", "Asia/Seoul", "^KS11", "KRW",
                    ("09:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00")),
}

ASSETS = [
    Asset("0700", "0700.HK", "HKEX", "Tencent", "騰訊",
          rf"(?:騰訊|腾讯)(?!財經|财经|新聞|新闻|網|网|科技訊|科技讯)|\bTencent\b|企鵝股|{_hk_code('0700')}", r"(?:騰訊|腾讯)\s*#?\s*(?:音樂|音乐)|Tencent Music", ("騰訊", "0700")),
    Asset("9988", "9988.HK", "HKEX", "Alibaba", "阿里巴巴",
          rf"阿里巴巴|(?<![默穆])阿里(?=系|雲|云|千|升|跌|涨|漲|挫|彈|弹|發|发|股|及|和|、|與|与|將|将|集|[A-Z\s,，:：(（]|$)|\bAlibaba\b|{_hk_code('9988')}|(?<!\d)9988(?!\d)",
          r"阿里健康|阿里影業|阿里影业", ("阿里巴巴", "9988")),
    Asset("1810", "1810.HK", "HKEX", "Xiaomi", "小米",
          rf"小米(?!粥|椒|飯|饭)|\bXiaomi\b|{_hk_code('1810')}|(?<!\d)1810(?!\d)", "", ("小米", "1810")),
    Asset("3690", "3690.HK", "HKEX", "Meituan", "美團",
          rf"美團|美团|\bMeituan\b|{_hk_code('3690')}|(?<!\d)3690(?!\d)", "", ("美團", "3690")),
    Asset("1211", "1211.HK", "HKEX", "BYD", "比亞迪",
          rf"比亞迪|比亚迪|\bBYD\b|{_hk_code('1211')}|(?<!\d)1211(?!\d)", r"比亞迪電子|比亚迪电子|BYD Electronic", ("比亞迪", "1211")),
    Asset("005930", "005930.KS", "KRX", "Samsung Electronics", "삼성전자",
          r"삼성전자(?!서비스|판매|로지텍)|삼전(?!동|역|도)|\d{1,2}\s?만\s?전자|005930|Samsung Electronics", "", ("삼성전자",), "전자"),
    Asset("000660", "000660.KS", "KRX", "SK hynix", "SK하이닉스",
          r"(?:SK\s?)?하이닉스|하닉|\d{1,3}\s?만\s?닉스|000660|SK\s?hynix", "", ("SK하이닉스",), "닉스"),
    Asset("005380", "005380.KS", "KRX", "Hyundai Motor", "현대차",
          r"현대차(?!증권|그룹주)|현대자동차|현차(?!장)|005380|Hyundai Motor", r"[(（]현대차[)）]", ("현대차",), "현차"),
    Asset("012450", "012450.KS", "KRX", "Hanwha Aerospace", "한화에어로스페이스",
          r"한화에어로(?:스페이스)?|한에어로|012450|Hanwha Aerospace", "", ("한화에어로스페이스",), "에어로"),
    Asset("373220", "373220.KS", "KRX", "LG Energy Solution", "LG에너지솔루션",
          r"LG\s?에너지\s?솔루션|LG\s?엔솔|엔솔|373220|LG\s?Energy Solution|LGES", "", ("LG에너지솔루션",), "엔솔"),
]
BY_CODE = {a.code: a for a in ASSETS}

# Public Telegram channels. Subscriber counts are read at run time and used as follower counts.
TELEGRAM = {
    "KRX": ["FastStockNews", "corevalue", "YeouidoStory2", "bornlupin", "Yeouido_Lab", "cahier_de_market", "butler_works",
            "meritz_research", "kiwoom_semibat", "HI_GS", "bumgore", "hedgecat0301", "insidertracking"],
    "HKEX": ["jin10light", "jin10data", "golden_wind_news", "xhqcankao", "FinanceNewsDaily"],
}

APIFY_ACTORS = {
    "naver": "hgservices/naver-stock-discussion-scraper",
    "lihkg": "claude_code_reviewer/lihkg-scraper-en",
}


def _num(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


@dataclass(frozen=True)
class Budget:
    """Hard caps. The defaults keep one full run inside the $5 monthly credit of a free Apify account."""

    naver_posts_per_stock: int = int(_num("NAVER_POSTS_PER_STOCK", 180))
    naver_max_usd: float = _num("NAVER_MAX_USD", 2.4)
    lihkg_threads_per_keyword: int = int(_num("LIHKG_THREADS_PER_KEYWORD", 12))
    lihkg_threads_opened: int = int(_num("LIHKG_THREADS_OPENED", 40))
    lihkg_replies_per_thread: int = int(_num("LIHKG_REPLIES_PER_THREAD", 12))
    lihkg_max_usd: float = _num("LIHKG_MAX_USD", 2.1)
    exa_results_per_asset: int = int(_num("EXA_RESULTS_PER_ASSET", 10))
