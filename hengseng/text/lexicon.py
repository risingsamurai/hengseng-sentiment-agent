"""How Hong Kong and Korean retail traders really talk, scored from -3 (very bearish) to +3 (very bullish).

`positions` says what the writer is doing with the stock, not how they feel. The two often disagree: someone who is
"물렸다" (trapped) or "坐艇" (sitting in the boat) is long and unhappy, which is a different signal from a seller.
"""

from __future__ import annotations

import re

KO = {
    # slang from Korean stock boards
    "떡상": 3, "떡락": -3, "상한가": 3, "하한가": -3, "불기둥": 3, "폭등": 3, "폭락": -3, "급등": 2, "급락": -2, "나락": -3, "한강": -3,
    "가즈아": 2.5, "가자": 1, "간다": 1.5, "쏜다": 2, "쏴라": 1.5, "날아간다": 2.5, "로켓": 2, "줍줍": 1.5, "풀매수": 2.5, "몰빵": 2,
    "개미털기": 0.5, "개잡주": -3, "잡주": -2.5, "쓰레기": -2.5, "망했": -2.5, "망한": -2.5, "끝났": -2, "설거지": -2.5, "물렸": -1.5, "물린": -1.5,
    "구조대": -1.5, "존버": 0.5, "손절": -2, "익절": 0.5, "탈출": -1.5, "도망": -2.5, "튀어": -2, "거품": -2, "고점": -1.2, "저점": 1, "바닥": 0.6,
    "반등": 1.5, "신고가": 2.5, "신저가": -2.5, "저평가": 2, "고평가": -1.5, "호구": -1.5, "흑우": -1.5, "공매도": -1, "악재": -2, "호재": 2,
    "답이 없": -2, "답없": -2, "실망": -2, "불안": -1.5, "공포": -1.5, "대박": 2, "쪽박": -2.5, "수익": 1, "손실": -1.2, "음전": -1.5, "양전": 1.5,
    # news and broker language
    "상승": 1.2, "하락": -1.2, "강세": 1.5, "약세": -1.5, "상향": 1.8, "하향": -1.8, "순매수": 1.2, "순매도": -1.2, "수혜": 1.5, "기대": 0.8, "우려": -1.3,
    "호실적": 2, "어닝 서프라이즈": 2.5, "어닝 쇼크": -2.5, "적자": -1.5, "흑자": 1.5, "최대 실적": 2.2, "사상 최대": 1.8, "수주": 1.3, "계약 체결": 1.3,
    "성장": 0.8, "부진": -1.6, "둔화": -1.3, "개선": 1.2, "악화": -1.6, "리콜": -1.6, "파업": -1.5, "소송": -1, "해킹": -1.6, "감산": -0.6, "증설": 0.8,
    "최선호": 2, "매수 의견": 1.5, "돌파": 1.5, "이탈": -1.2, "차질": -1.4, "지연": -1, "승인": 1, "철회": -1.2, "제재": -1.4, "관세": -0.8,
}
ZH = {
    # Cantonese and Hong Kong trader slang
    "食胡": 2.5, "大升": 2.5, "爆升": 3, "狂升": 3, "炒上": 1.8, "起飛": 2.5, "衝上": 2, "撈底": 1, "抄底": 1, "插水": -3, "大跌": -2.5, "暴跌": -3, "狂跌": -3,
    "瀉": -2, "坐艇": -1.8, "坐貨": -1.2, "蟹貨": -1.8, "大閘蟹": -2, "被套": -1.8, "收皮": -2.5, "仆街": -2.5, "垃圾": -2.2, "廢股": -2.5, "死貓彈": -2,
    "陰跌": -2, "陰乾": -2, "跌穿": -2, "升穿": 2, "夾倉": 1.8, "夾淡倉": 2, "挾淡倉": 2, "走貨": -1.5, "散水": -2, "派貨": -2, "接火棒": -2, "韭菜": -1.5,
    "割肉": -2, "止蝕": -1.6, "止賺": 0.4, "牛證": 0.8, "熊證": -0.8, "睇好": 2, "睇淡": -2, "有排跌": -2.5, "未見底": -2, "見底": 1.5, "企穩": 1, "無運行": -2,
    "冇運行": -2, "平過": 0.8, "抵買": 2, "值博": 1.5, "財息兼收": 2,
    # news and broker language
    "看好": 1.8, "看淡": -1.8, "利好": 2, "利淡": -2, "利空": -2, "上調": 1.8, "下調": -1.8, "升": 0.9, "漲": 0.9, "跌": -0.9, "挫": -1.4, "彈": 0.9, "反彈": 1.3,
    "回落": -0.9, "走強": 1.4, "走弱": -1.4, "新高": 2, "新低": -2, "淨流入": 1.2, "淨流出": -1.2, "淨買入": 1.2, "淨賣出": -1.2, "增持": 1.6, "減持": -1.6, "回購": 1.4,
    "跑贏": 1.6, "跑輸": -1.6, "買入": 1.3, "沽售": -1.5, "沽空": -1.2, "優於": 1, "勝預期": 2, "遜預期": -2, "超預期": 1.8, "不及預期": -2, "虧損": -1.5, "轉虧": -2,
    "盈利增": 1.6, "增長": 1, "下滑": -1.3, "裁員": -1.4, "召回": -1.6, "調查": -1.2, "罰款": -1.6, "制裁": -1.6, "限制": -0.9, "合作": 0.7, "獲批": 1.2, "突破": 1.3,
    "壓力": -0.9, "疲弱": -1.5, "強勁": 1.6, "減價": -0.8, "價格戰": -1.4, "三重底": 1.5, "破頂": 2,
}
EMOJI = {"🚀": 2, "📈": 1.2, "📉": -1.2, "🔥": 1, "💎": 1, "😭": -1, "🤡": -1.5, "👍": 0.8, "👎": -1.2, "🐮": 1.5, "🐻": -1.5}

POSITIONS = {
    "KRX": {
        "short": r"공매도\s?(?:쳤|했|중|간다)|숏\s?(?:쳤|잡|들어|포지션|간다)|인버스\s?(?:샀|탔|매수|간다)|곱버스\s?(?:샀|탔|매수|간다|풀)",
        "trapped": r"물렸|물린|물려|구조대|평단.{0,12}(?:인데|언제|살려)|본전만|탈출\s?(?:각|시켜|하고\s?싶)|마이너스\s?\d+",
        "sold": r"(?:전량|다)\s?(?:매도|팔)|팔았|팔아버|매도\s?(?:했|함|완료)|익절\s?(?:했|함|완료)|손절\s?(?:했|함|완료|쳤)|털었|정리했|나왔습니다",
        "buying": r"풀매수|몰빵|줍줍|추매|매수\s?(?:했|함|완료|합니다|들어)|샀(?:다|습|어|음)|담았|물타기|불타기|더\s?사|주\s?추가",
        "holding": r"존버|홀딩|보유\s?중|들고\s?(?:있|간다|갑)|안\s?판다|장투|평단",
        "watching": r"관망|지켜보|언제\s?사|사도\s?(?:될|되)|들어가도\s?(?:될|되)|매수\s?타이밍",
    },
    "HKEX": {
        "short": r"沽空咗|做空|揸淡|淡倉在手|買咗?(?:熊證|認沽|沽証|PUT)|熊證在手|short咗",
        "trapped": r"坐艇|坐貨|蟹貨|大閘蟹|被套|套牢|返家鄉|幾時解凍|蝕緊|損手",
        "sold": r"沽(?:咗|晒|清|出咗)|走咗|走晒|止蝕咗|止賺咗|清倉|獲利離場|放咗",
        "buying": r"買咗|入咗|入貨|撈底|撈咗|抄底|溝貨|加倉|買(?:咗)?牛證|ALL\s?IN|掃貨|繼續買",
        "holding": r"長揸|揸住|揸緊|持有(?:中|緊)|坐定|唔(?:放|沽)|收息|有貨在手|月供",
        "watching": r"觀望|睇定啲|等位|幾錢(?:入|買)|值唔值得買|可唔可以入|入唔入得|等跌",
    },
}
SIDE = {"short": -1, "trapped": 1, "sold": -1, "buying": 1, "holding": 1, "watching": 0}

NEG_KO_AFTER = re.compile(r"^.{0,4}?(?:지\s?않|지\s?못|안\s?하|안\s?된|아니|없|못\s)")
NEG_KO_BEFORE = re.compile(r"(?:안|못)\s?$")
NEG_ZH_BEFORE = re.compile(r"(?:唔|不|未|無|冇|沒有|没有|非|否認|停止|並未|难|難)(?:會|再|見|太|係|是)?$")
QUESTION = re.compile(r"[?？]|나요|까요|嗎|咩|未呀|呢$")
RECAP = re.compile(r"(?:收|現|高見|低見|曾|最多|半日|마감|장중|현재)?\s?(?:涨|漲|升|跌|挫|彈|상승|하락|급등|급락|강세|약세|▲|▼|\+|-)\s?(?:超|逾|近|幅|約|约)*\s?\d+(?:\.\d+)?\s?[%％]"
                   r"|\d+(?:\.\d+)?\s?[%％]\s?(?:상승|하락|급등|급락|오른|내린|올라|내려|강세|약세)")


def _regex(words: dict[str, float]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)))


_RX = {"KRX": (_regex(KO), KO), "HKEX": (_regex(ZH), ZH)}


def score(text: str, exchange: str) -> tuple[float, int]:
    """Return a score from -1 to 1 and the number of cues found. Longer phrases win over the words inside them."""
    rx, words = _RX[exchange]
    total, n = 0.0, 0
    for m in rx.finditer(text):
        w = words[m[0]]
        before, after = text[max(0, m.start() - 5):m.start()], text[m.end():m.end() + 8]
        if exchange == "KRX" and (NEG_KO_AFTER.search(after) or NEG_KO_BEFORE.search(before)) or exchange == "HKEX" and NEG_ZH_BEFORE.search(before):
            w *= -0.7
        total, n = total + w, n + 1
    for e, w in EMOJI.items():
        k = min(text.count(e), 3)
        total, n = total + w * k, n + k
    if n and QUESTION.search(text[-40:]):
        total *= 0.6
    return (total / (n**0.5 * 2 + 1.5)) / (1 + abs(total) / (n**0.5 * 2 + 1.5)) if n else 0.0, n


def position(text: str, exchange: str) -> str:
    """The first match wins, ordered from the most to the least specific."""
    for name, pattern in POSITIONS[exchange].items():
        if re.search(pattern, text, re.I):
            return name
    return ""


def is_recap(text: str) -> bool:
    """True when the text mostly reports a move that already happened. That is an echo of the price, not an opinion."""
    return bool(RECAP.search(text))
