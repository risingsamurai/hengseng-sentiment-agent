from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from hengseng.collect import aastocks, apify, exa, telegram
from hengseng.collect.base import frame, rows
from hengseng.config import BY_CODE


def test_naive_times_are_refused():
    with pytest.raises(ValueError, match="time zone"):
        rows("HKEX", "騰訊", datetime(2026, 12, 23, 10))


def test_naver_rows():
    item = {"type": "post", "stockCode": "005930", "postId": "1", "title": "가즈아", "text": "풀매수", "writtenAt": "2026-12-23T10:00:00+09:00",
            "author": "kim", "isHolderVerified": True, "views": 12, "likes": 3, "dislikes": 1, "isCleanbotPassed": True}
    spam, notice = item | {"postId": "2", "isCleanbotPassed": False}, item | {"postId": "3", "type": "notice"}
    df = frame(apify.parse_naver([item, spam, notice]))
    assert len(df) == 1
    r = df.iloc[0]
    assert r["ts"].isoformat() == "2026-12-23T01:00:00+00:00"
    assert r["holder"]
    assert r["author"] != "kim"


def test_lihkg_replies_inherit_the_thread_stock():
    thread = {"thread_id": "9", "title": "騰訊幾時返400", "own_text": "有冇人撈", "created_at": 1782180000, "author": "a", "like_count": 2, "reply_count": 1}
    reply = {"thread_id": "9", "reply_id": "77", "own_text": "坐艇中", "created_at": "2026-12-23T04:00:00Z", "author": "b"}
    other = {"thread_id": "9", "reply_id": "78", "own_text": "不如買比亞迪", "created_at": "2026-12-23T04:01:00Z", "author": "c"}
    df = frame(apify.parse_lihkg([thread, reply, other]))
    assert df.set_index("post_id")["ticker"].to_dict() == {"9-0": "0700", "9-77": "0700", "9-78": "1211"}


def test_aastocks_times_and_votes():
    n = {"id": "NOW.1", "dt": "2026/12/22 18:25", "h": "騰訊回購", "s": "AAFN", "bucnt": "63", "becnt": "38", "rcnt": "40"}
    r = aastocks.parse_feed([n], "0700")[0]
    assert r["ts"] == datetime(2026, 12, 22, 10, 25, tzinfo=UTC)
    assert (r["bull_votes"], r["bear_votes"]) == (63, 38)


def test_telegram_page():
    html = """<div class="tgme_channel_info_counter"><span class="counter_value">12.9K</span> <span class="counter_type">subscribers</span></div>
    <div class="tgme_widget_message" data-post="chan/42"><div class="js-message_text">삼성전자 급등<br>수혜</div>
    <span class="tgme_widget_message_views">1.5K</span><time datetime="2026-12-23T01:02:03+00:00"></time></div>"""
    got, oldest, _ = telegram.parse(html, "KRX")
    assert oldest == 42
    assert got[0]["ticker"] == "005930"
    assert got[0]["followers"] == 12900
    assert got[0]["views"] == 1500
    assert "\n" in got[0]["text"]


def test_exa_date_only_news_is_never_dated_early():
    r = SimpleNamespace(published_date="2026-12-22T00:00:00.000Z", title="騰訊回購", text="", url="https://x.test/a")
    assert exa.parse([r], "0700", "HKEX", BY_CODE["0700"].pattern)[0]["ts"].hour == 23


def test_lihkg_keeps_only_stock_talk():
    keep = [{"category": "財經台", "title": "小米點睇"}, {"category": "時事台", "title": "港股好慘"}]
    drop = [{"category": "手機台", "title": "小米賣電話咁有誠意"}, {"category": "體育台", "title": "艾阿里球星"}]
    assert [apify.about_stocks(t) for t in keep + drop] == [True, True, False, False]


def test_news_is_never_dated_in_the_future():
    today = datetime.now(UTC).strftime("%Y-%m-%dT00:00:00.000Z")
    r = SimpleNamespace(published_date=today, title="騰訊回購", text="", url="https://x.test/b")
    assert exa.parse([r], "0700", "HKEX", BY_CODE["0700"].pattern)[0]["ts"] <= datetime.now(UTC)
