"""Unit tests for utils.textclean: title/byline/source parsing.

These guard two real bugs found during development:
  * a byline regex that swallowed a whole first paragraph
    ("新浪财经讯 美国劳工部周五公布的数据显示，……")
  * a source clause ("新华社北京12月3日电（记者 王茜）") only partly removed

Run:  python -X utf8 tests/test_textclean.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.textclean import (SOURCE_MARKERS, build_input, first_sentence,
                             parse_document, strip_lead_source)


def test_title_is_first_line_and_byline_line_is_dropped():
    d = parse_document("黑莓滑盖机9800再爆新图\n文/邹蕾\n　　作为黑莓首款滑盖手机，曝光新图。")
    assert d["title"] == "黑莓滑盖机9800再爆新图"
    assert d["byline"] == "文/邹蕾"
    assert "邹蕾" not in d["body_clean"]
    assert "byline_line" in "".join(d["clean_fired"])


def test_source_marker_prefixed_lead_is_removed_but_content_kept():
    d = parse_document("收评：沪基指大跌3.68%\n\n　　新浪财经讯 周三沪深基指大幅低开，跌幅均逾3%。")
    assert d["title"] == "收评:沪基指大跌3.68%"
    assert d["body_clean"].startswith("周三沪深基指大幅低开")
    assert "新浪财经讯" not in d["body_clean"]
    assert "lead_source" in d["clean_fired"]


def test_full_dateline_with_place_and_reporter_is_removed():
    d = parse_document("教育部通知\n　　新华社北京12月3日电（记者 王茜）教育部日前发出通知。")
    assert d["body_clean"].startswith("教育部日前发出通知")
    assert set(d["clean_fired"]) >= {"lead_source", "place_date"}


def test_sentence_bearing_body_line_is_never_treated_as_byline():
    """Regression: a 39-char line starting with 本报讯 must NOT be dropped."""
    for head in ("本报讯 在昨天进行的一场NBA常规赛中，湖人队客场取胜。",
                 "新浪财经讯 美国劳工部周五公布的数据显示，就业人口减少。"):
        d = parse_document("标题\n　　" + head)
        assert d["byline"] == "", d["byline"]
        assert d["body_clean"], "body must not be emptied"
        assert len(d["body_clean"]) > 10


def test_reporter_credit_line_is_removed():
    d = parse_document("中关村追债\n　　实际控制人案情未了\n　　□ 本报记者 吕 东\n　　年报于日前出炉。")
    assert "本报记者" in d["byline"]
    assert d["body_clean"].startswith("实际控制人案情未了")
    assert "吕 东" not in d["body_clean"]


def test_no_false_positive_on_content_starting_with_place_year():
    d = parse_document("奥运筹备\n　　北京奥组委今天召开新闻发布会，介绍场馆进展。")
    assert d["body_clean"].startswith("北京奥组委")
    assert d["clean_fired"] == []


def test_titles_are_never_cleaned():
    d = parse_document("新华社授权发布：某项决定\n　　正文内容在此。")
    assert d["title"] == "新华社授权发布:某项决定"
    assert "source_markers_head600" in d


def test_strip_lead_source_is_bounded():
    long = "本报讯 " + ("内容" * 60)
    out, fired = strip_lead_source(long)
    assert out.startswith("内容") and fired == ["lead_source"]
    # must never consume an entire paragraph
    assert len(out) > len(long) - 20


def test_first_sentence_and_views():
    body = "第一句话结束。第二句话也结束了。"
    assert first_sentence(body, 120) == "第一句话结束。"
    d = parse_document("标题\n　　" + body)
    assert build_input(d, "title") == "标题"
    assert build_input(d, "title_lead").startswith("标题 第一句话结束。")
    assert build_input(d, "full") == "标题 " + body
    assert build_input(d, "title_head128").startswith("标题")
    try:
        build_input(d, "bogus")
        raise AssertionError("unknown form must raise")
    except ValueError:
        pass


def test_marker_lexicon_is_longest_first():
    pairs = [("中国新闻网", "中新网"), ("腾讯体育讯", "腾讯体育"),
             ("网易娱乐讯", "网易娱乐"), ("搜狐娱乐", "搜狐网")]
    checked = 0
    for a, b in pairs:
        if a in SOURCE_MARKERS and b in SOURCE_MARKERS:
            assert SOURCE_MARKERS.index(a) < SOURCE_MARKERS.index(b), \
                f"{a} must be matched before {b}"
            checked += 1
    assert checked >= 2, checked
    lengths = [len(m) for m in SOURCE_MARKERS]
    assert lengths == sorted(lengths, reverse=True), \
        "the whole lexicon must be ordered longest-first"


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    bad = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                        # noqa: BLE001
            bad += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"{len(fns) - bad}/{len(fns)} passed")
    sys.exit(1 if bad else 0)
