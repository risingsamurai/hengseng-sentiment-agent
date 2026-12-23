import pytest

from hengseng.collect.base import anon, count, tickers_in
from hengseng.config import BY_CODE
from hengseng.levels import crowd_prices
from hengseng.text import lexicon
from hengseng.text.segment import focus


@pytest.mark.parametrize(("text", "ex", "codes"), [
    ("騰訊今日升4%，美團跟升", "HKEX", {"0700", "3690"}),
    ("腾讯音乐跌超2%", "HKEX", set()),
    ("（腾讯财经）麦当劳中国", "HKEX", set()),
    ("伊朗阿里·萨利姆空军基地", "HKEX", set()),
    ("阿里雲收入增長", "HKEX", {"9988"}),
    ("成交額700億元", "HKEX", set()),
    ("$0700 見400", "HKEX", {"0700"}),
    ("삼전 20만전자 가즈아", "KRX", {"005930"}),
    ("하닉 물렸다", "KRX", {"000660"}),
    ("삼성전자서비스 채용", "KRX", set()),
    ("(현대차) 흔들리지 않을 실적", "KRX", set()),  # the broker, not the car maker
])
def test_tickers(text, ex, codes):
    assert {a.code for a in tickers_in(text, ex)} == codes


@pytest.mark.parametrize(("text", "ex", "sign"), [
    ("내일 떡상 가즈아", "KRX", 1), ("완전 떡락 망했다", "KRX", -1), ("상승하지 않는다", "KRX", -1),
    ("今日大升 食胡", "HKEX", 1), ("插水喇 收皮啦", "HKEX", -1), ("唔會大跌", "HKEX", 1),
])
def test_slang_sign(text, ex, sign):
    s, n = lexicon.score(text, ex)
    assert n > 0
    assert s * sign > 0


def test_score_is_bounded_and_silent_without_cues():
    assert lexicon.score("오늘 점심 메뉴", "KRX") == (0.0, 0)
    assert -1 < lexicon.score("떡락 폭락 나락 " * 50, "KRX")[0] < -0.5


@pytest.mark.parametrize(("text", "ex", "want"), [
    ("평단 21만에 물렸다 구조대 언제", "KRX", "trapped"), ("오늘 풀매수 했다", "KRX", "buying"), ("전량 매도 완료", "KRX", "sold"),
    ("坐艇中 幾時返家鄉", "HKEX", "trapped"), ("沽咗晒", "HKEX", "sold"), ("長揸收息", "HKEX", "holding"), ("開市喇", "HKEX", ""),
])
def test_position(text, ex, want):
    assert lexicon.position(text, ex) == want


def test_focus_keeps_only_the_clause_about_the_stock():
    t = "热门中概股里，蔚来跌6.3%，阿特斯跌4.8%，大全新能源跌3.4%，小鹏跌3.3%，阿里巴巴跌2.7%，腾讯涨1.4%，网易涨0.1%，联想涨1.1%。"
    f = focus(t, BY_CODE["0700"], "telegram")
    assert "腾讯涨1.4%" in f
    assert "蔚来" not in f
    assert "阿里巴巴" not in f


@pytest.mark.parametrize(("code", "price", "text", "want"), [
    ("005930", 180800, "곧 20만전자 간다", [(200000, "call")]),
    ("005930", 180800, "평단 19만 5천원", [(195000, "cost")]),
    ("000660", 1177000, "120만닉스 가자", [(1200000, "call")]),
    ("0700", 360.6, "下星期見400", [(400, "call")]),
    ("0700", 360.6, "目標價430元", [(430, "target")]),
    ("0700", 360.6, "成交700億元 升4%", []),
])
def test_crowd_prices(code, price, text, want):
    assert crowd_prices(text, BY_CODE[code], price) == want


def test_helpers():
    assert count("57.6K") == 57600
    assert count("1.2만") == 12000
    assert anon("someone") != "someone"
    assert anon("") == ""
