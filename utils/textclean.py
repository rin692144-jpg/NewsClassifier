"""THUCNews document parsing + source-fingerprint cleaning.

THUCNews files look like::

    OS 6版本系统 黑莓滑盖机9800再爆新图      <- line 1: title
    文/邹蕾                                  <- line 2: byline (optional)
    　　作为黑莓首款滑盖手机……                <- body paragraphs

    收评：沪基指大跌3.68% 全天震荡下挫
                                             <- blank
    　　新浪财经讯 周三沪深基指大幅低开……     <- body starting with a source marker

`parse_document` returns the title, an optional byline, the raw body and a
cleaned body with the source/byline fingerprint removed.  Cleaning is
deliberately conservative and *measured*: every document records how many
characters were stripped and which markers fired, so `shortcut_diagnosis.py`
can quantify the effect instead of assuming it.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- normalising

_WS_MAP = {
    "\u3000": " ",   # ideographic space
    "\xa0": " ",     # nbsp
    "\u2007": " ",
    "\u202f": " ",
    "\u2009": " ",
    "\ufeff": "",    # BOM
    "\u200b": "",    # zero width space
    "\t": " ",
}

# ------------------------------------------------------------- source markers
# Ordered longest-first so that greedy matching removes the most specific
# string available ("中国新闻网" before "中新网").
SOURCE_MARKERS = sorted([
    "新浪财经讯", "新浪娱乐讯", "新浪科技讯", "新浪体育讯", "世华财讯", "和讯消息",
    "中国新闻网", "中新社电", "中新网", "新华社", "新华网", "人民网", "人民日报",
    "腾讯体育", "腾讯娱乐", "腾讯科技", "腾讯网", "网易娱乐", "网易体育", "网易科技",
    "搜狐娱乐", "搜狐体育", "搜狐科技", "搜狐财经", "搜狐网", "凤凰网", "环球网",
    "央视", "央视网", "经济观察报", "证券时报", "上海证券报", "中国证券报", "证券日报",
    "第一财经日报", "每日经济新闻", "21世纪经济报道", "京华时报", "新京报", "北京晨报",
    "北京晚报", "扬子晚报", "新民晚报", "新闻晨报", "广州日报", "南方都市报",
    "深圳商报", "楚天都市报", "华西都市报", "齐鲁晚报", "钱江晚报", "体坛周报",
    "足球报", "篮球报", "现代快报", "东方早报", "新闻晚报", "信息时报", "新快报",
    "美联社", "路透社", "法新社", "彭博社", "道琼斯", "华尔街日报", "金融时报",
    "经济日报", "工人日报", "中国青年报", "光明日报", "法制晚报", "中国日报",
    "国际在线", "北方网", "大洋网", "红网", "东方网", "千龙网", "四川新闻网",
], key=len, reverse=True)

_MARKER_ALT = "|".join(re.escape(m) for m in SOURCE_MARKERS)

# A line that is only a credit / byline.
_BYLINE_LINE_RE_UNUSED = re.compile(
    r"^\s*[□■◆●◇\s]*"
    r"(?:"
    r"(?:文|图|摄|撰文|整理|编辑|记者|本报|本网|本刊|特约|通讯员|实习)"
    r"|" + _MARKER_ALT +
    r")"
)

# Leading source clause inside the first body line, e.g.
#   "新浪财经讯 周三……" / "本报讯（记者张三）……" / "中新网12月3日电 ……"
_LEAD_SOURCE_RE = re.compile(
    r"^\s*"
    r"(?:(?P<marker>" + _MARKER_ALT + r")|(?P<benbao>本[报网刊]讯?)|(?P<zhongxin>中新[社网]))"
    r"\s*(?:讯|电|消息|报道|专讯|专电)?"
    r"\s*(?:[（(][^）)]{0,30}[）)])?"
    r"\s*(?:\d{1,4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)?"
    r"\s*(?:\d{1,2}\s*月\s*\d{1,2}\s*日)?"
    r"\s*(?:[（(【]?[^（）()【】，。]{0,24}(?:记者|报道|编辑|摄)[^（）()【】，。]{0,16}[）)】]?)?"
    r"\s*[，,、：:；;\-\s]*"
)

_REPORT_BY_RE = re.compile(
    r"^\s*[（(【]?\s*[^（）()【】，。！？、]{0,12}(?:记者|通讯员|实习生|编辑)"
    r"[^（）()【】，。！？]{0,12}\s*(?:报道|摄|文|发|整理)?\s*[）)】]?\s*[，,、：:；;\-\s]*"
)

# "北京12月3日电(记者 xx)" / "上海2009年5月4日讯" -- place + dateline.
_PLACE_DATE_RE = re.compile(
    r"^\s*[\u4e00-\u9fa5]{2,6}?\s*(?:\d{1,4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*日"
    r"\s*(?:讯|电|消息|报道)?"
    r"\s*(?:[（(][^）)]{0,30}[）)])?"
    r"\s*[，,、：:；;\-\s]*"
)

_DATE_PREFIX_RE = re.compile(
    r"^\s*(?:北京时间\s*)?(?:\d{1,4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*日"
    r"\s*(?:讯|电|消息|报道)?\s*[，,、：:；;\-\s]*"
)


def normalize_text(text: str) -> str:
    """Normalise unicode whitespace; keep every other character untouched."""
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _WS_MAP.items():
        if src in text:
            text = text.replace(src, dst)
    return text


def split_lines(text: str) -> list[str]:
    """Non-empty, stripped lines."""
    return [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]


# Pure credit lines: "文/邹蕾", "来源：新华网", "□ 本报记者 吕 东", "责任编辑 张三"
CREDIT_ONLY_RE = re.compile(
    r"^\s*[□■◆●◇·\s]*"
    r"(?:"
    r"(?:文|图|摄|撰文|整理|摄影|图片|资料)\s*/"
    r"|(?:来源|资料来源|出处|编辑|责任编辑|审核|监制|策划|统筹|记者|本报记者|摄影)\s*[:：]"
    r"|[\u4e00-\u9fa5A-Za-z]{0,12}(?:记者|通讯员|实习生|特约记者)"
    r")"
    r"[\u4e00-\u9fa5A-Za-z·\s]{0,16}\s*$"
)

_SENTENCE_END_RE = re.compile(r"[。！？!?；;]")


def _is_byline(line: str, max_len: int) -> bool:
    """True only for *standalone* credit lines.

    Guard rails: a line containing sentence punctuation, or a line that still
    carries substantial content after the source clause is removed, is treated
    as body text.  This prevents "本报讯 在昨天进行的……" or
    "新浪财经讯 美国劳工部……" from being discarded wholesale.
    """
    if len(line) > max_len:
        return False
    if _SENTENCE_END_RE.search(line):
        return False
    if CREDIT_ONLY_RE.match(line):
        return True
    stripped, fired = strip_lead_source(line)
    return bool(fired) and len(stripped) <= 8


def strip_lead_source(line: str) -> tuple[str, list[str]]:
    """Remove leading source/date/reporter clauses from a body line.

    Returns ``(cleaned_line, fired_patterns)``.  Applied at most twice so a
    line such as "本报讯 中新网12月3日电 ……" is fully cleaned but ordinary
    prose is never eaten.
    """
    fired: list[str] = []
    out = line
    for _ in range(3):
        before = out
        m = _LEAD_SOURCE_RE.match(out)
        if m and m.end() > 0 and m.group(0).strip():
            out = out[m.end():]
            fired.append("lead_source")
        m = _REPORT_BY_RE.match(out)
        if m and m.group(0).strip():
            out = out[m.end():]
            fired.append("reporter_by")
        m = _DATE_PREFIX_RE.match(out)
        if m and m.group(0).strip():
            out = out[m.end():]
            fired.append("date_prefix")
        m = _PLACE_DATE_RE.match(out)
        if m and m.group(0).strip():
            out = out[m.end():]
            fired.append("place_date")
        if out == before:
            break
    return out.strip(), fired


def first_sentence(body: str, max_chars: int) -> str:
    """First sentence of the body, capped at ``max_chars`` characters."""
    if not body:
        return ""
    parts = re.split(r"(?<=[。！？!?；;])", body, maxsplit=1)
    sent = parts[0].strip() if parts else body.strip()
    # Only merge when the first fragment is a genuine fragment (e.g.
    # "第1名。北京队……"), not whenever the sentence happens to be short:
    # the old threshold of 8 chars silently turned every <=7-char lead sentence
    # into the whole 120-char window, so `title_lead` was not "title + first
    # sentence" for those documents.
    if len(sent) < 4 and len(parts) > 1:
        sent = (parts[0] + parts[1]).strip()
    return sent[:max_chars]


def parse_document(
    text: str,
    *,
    strip_source: bool = True,
    byline_max_len: int = 40,
    lead_max_chars: int = 120,
    head_chars: int = 128,
    scan_byline_lines: int = 3,
) -> dict:
    """Parse one raw THUCNews document into title / body / derived views."""
    raw = normalize_text(text)
    lines = split_lines(raw)

    title = lines[0] if lines else ""
    rest = lines[1:]
    body_raw = " ".join(rest).strip()

    # ---- drop standalone credit lines (scanned per line, before joining) --
    bylines: list[str] = []
    kept: list[str] = []
    for idx, line in enumerate(rest):
        if idx < scan_byline_lines and _is_byline(line, byline_max_len):
            bylines.append(line)
        else:
            kept.append(line)

    fired: list[str] = []
    if bylines:
        fired.append(f"byline_line:{len(bylines)}")

    if strip_source and kept:
        kept[0], f = strip_lead_source(kept[0])
        fired.extend(f)
        if not kept[0]:
            kept.pop(0)

    body_clean = " ".join(ln for ln in kept if ln).strip()
    byline = " ".join(bylines)

    # some bodies repeat the title verbatim
    if title and body_clean.startswith(title):
        body_clean = body_clean[len(title):].strip()
        fired.append("title_repeat")

    lead = first_sentence(body_clean, lead_max_chars)
    head = body_clean[:head_chars]

    markers_in_raw = [m for m in SOURCE_MARKERS if m in raw[:600]]

    return {
        "title": title,
        "byline": byline,
        "body_raw": body_raw,
        "body_clean": body_clean,
        "lead": lead,
        "head": head,
        "n_chars_raw": len(raw),
        "n_title_chars": len(title),
        "n_body_chars_raw": len(body_raw),
        "n_body_chars_clean": len(body_clean),
        "chars_stripped": max(0, len(body_raw) - len(body_clean)),
        "clean_fired": fired,
        "source_markers_head600": markers_in_raw,
        "is_empty": not title and not body_raw,
    }


# ------------------------------------------------------------- input forms

def build_input(doc: dict, form: str) -> str:
    """Materialise one of the four calibration input forms.

    All forms are built from the *cleaned* fields; `shortcut_diagnosis.py`
    separately evaluates the uncleaned variants.
    """
    title = doc.get("title", "")
    if form == "title":
        return title
    if form == "title_lead":
        return (title + " " + doc.get("lead", "")).strip()
    if form == "title_head128":
        return (title + " " + doc.get("head", "")).strip()
    if form == "full":
        return (title + " " + doc.get("body_clean", "")).strip()
    raise ValueError(f"unknown input form: {form}")