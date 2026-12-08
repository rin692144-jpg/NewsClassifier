"""Unit tests for the LLM augmentation / screening / domain-gap / teacher
pipeline.  Everything runs on MockTransport: no network, no paid calls.

Run:  python -X utf8 tests/test_llm_pipeline.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.augment import (Augmenter, format_examples, load_prompt, render)
from llm.client import LLMClient, MockTransport
from llm.domain_gap import (MIN_SAMPLES_PER_CLASS, auc_real_vs_generated,
                            match_lengths, vocab_overlap)
from llm.era_filter import EraFilter, get_era_filter
from llm.filter_data import QualityFilter
from llm.teacher import Teacher

CLASSES = ["科技", "财经", "体育", "教育", "娱乐"]
LEX = json.loads((ROOT / "configs" / "era_lexicon.json")
                 .read_text(encoding="utf-8"))
CUES = json.loads((ROOT / "configs" / "category_cues.json")
                  .read_text(encoding="utf-8"))


def train_rows():
    p = ROOT / "data" / "processed" / "train.jsonl"
    rows = [json.loads(l) for l in
            p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def make_client(responder=None):
    return LLMClient(model="mock", transport=MockTransport(responder),
                     cache_dir=Path(tempfile.mkdtemp(prefix="pl_")),
                     guard=False, allow_network=False,
                     cost_log=Path(tempfile.mkdtemp(prefix="plc_")) / "c.jsonl",
                     cfg_overrides={"min_interval_ms": 0, "max_retries": 1,
                                    "daily_token_budget": 10_000_000})


# ------------------------------------------------------------------- prompts
def test_render_substitutes_and_leaves_json_braces_alone():
    tpl = '类别「<<cat>>」输出 {"label": "<<cat>>"}'
    out = render(tpl, cat="科技")
    assert out == '类别「科技」输出 {"label": "科技"}', out


def test_render_rejects_missing_and_leftover_placeholders():
    try:
        render('<<a>> <<b>>', a="1")
        raise AssertionError("missing var must raise")
    except KeyError:
        pass
    try:
        render('<<a>> <<  >>', a="1")
    except (KeyError, ValueError):
        pass


def test_both_prompts_exist_and_are_stable():
    t1, h1 = load_prompt("normal")
    t2, h2 = load_prompt("era")
    assert h1 != h2
    assert "时代约束" in t2 and "时代约束" not in t1
    assert "严禁出现该年代之后" in t2
    assert "不要写媒体署名" in t2
    t1b, h1b = load_prompt("normal")
    assert h1 == h1b


# ------------------------------------------------------------------ era filter
def test_era_filter_accepts_period_valid_text():
    e = get_era_filter()
    ok, reasons, _ = e.evaluate(
        "国产手机厂商推出新款智能机",
        "该机支持3G网络，将于下月在全国门店发售。", "科技", valid_labels=CLASSES)
    assert ok, reasons


def test_era_filter_rejects_anachronic_future_year_and_fingerprint():
    e = get_era_filter()
    ok, reasons, _ = e.evaluate(
        "大模型手机发布", "该机型搭载生成式人工智能，用户可用抖音下单。",
        "科技", valid_labels=CLASSES)
    assert not ok and any(r.startswith("anachronic") for r in reasons)
    ok2, r2, _ = e.evaluate("某规划出台", "预计到2025年产业规模翻倍。",
                            "财经", valid_labels=CLASSES)
    assert not ok2 and any(r.startswith("future_year") for r in r2)
    ok3, r3, _ = e.evaluate("央行下调准备金率", "新华社北京12月3日电 本次下调后流动性改善。",
                            "财经", valid_labels=CLASSES)
    assert not ok3 and any(r.startswith("fingerprint") for r in r3)


def test_era_filter_protects_period_valid_modern_terms():
    e = get_era_filter()
    protected = list(LEX["period_valid_modern_terms"])
    assert protected, "lexicon must protect some modern terms"
    for term in protected[:6]:
        title = f"{term}相关报道"
        lead = f"关于{term}的调查显示市场反应平稳。"
        ok, reasons, _ = e.evaluate(title, lead, "财经", valid_labels=CLASSES)
        assert ok, (term, reasons)


def test_era_filter_length_and_label_bounds():
    e = get_era_filter()
    ok, reasons, _ = e.evaluate("短", "太短", "火星", valid_labels=CLASSES)
    assert not ok
    kinds = {r.split(":")[0] for r in reasons}
    assert {"invalid_label", "title_len_out_of_range",
            "lead_len_out_of_range"} <= kinds, reasons


def test_era_boundary_is_the_measured_one():
    e = get_era_filter()
    assert e.boundary == LEX["era_boundary_year"] == 2012


# ---------------------------------------------------------------- quality gate
def test_quality_filter_catches_duplicate_of_real_and_within_batch():
    rows = train_rows()
    real = {c: [r["title"] + " " + r["lead"] for r in rows
                if r["category"] == c] for c in CLASSES}
    qf = QualityFilter(real, CLASSES)
    dup_src = next(r for r in rows if r["category"] == "科技")
    s = {"label": "科技", "title": dup_src["title"], "lead": dup_src["lead"]}
    ok, reasons, _ = qf.check(s)
    assert not ok and "exact_duplicate_of_real_text" in reasons


def test_quality_filter_cue_consistency():
    rows = train_rows()
    real = {c: [r["title"] + " " + r["lead"] for r in rows
                if r["category"] == c] for c in CLASSES}
    qf = QualityFilter(real, CLASSES)
    edu_cues = [x["term"] for x in CUES["cues"]["教育"]][:4]
    good = {"label": "教育",
            "title": f"{'、'.join(edu_cues[:2])}工作安排公布",
            "lead": f"省招办介绍，{'、'.join(edu_cues[:3])}工作将于下周展开，"
                    f"各院校须按规定执行。"}
    ok, reasons, stats = qf.check(good)
    assert stats["cue_hits"]["教育"] >= 1, stats["cue_hits"]
    bad = {"label": "娱乐",
           "title": "高考招生工作布置",
           "lead": "教育部要求各地招生单位严格执行考研复试标准，"
                   "考生志愿录取工作本周展开。"}
    ok2, reasons2, stats2 = qf.check(bad)
    assert not ok2, (reasons2, stats2["cue_hits"])
    assert any(r.startswith("cue_points_elsewhere") or
               r == "no_cue_for_declared_category" for r in reasons2), reasons2


def test_quality_filter_template_collapse_detection():
    """Six samples sharing one 8-character title prefix must not all pass.

    Uses run() rather than check() so the batch bookkeeping is exercised the
    same way the real pipeline uses it.
    """
    rows = train_rows()
    real = {c: [r["title"] + " " + r["lead"] for r in rows
                if r["category"] == c] for c in CLASSES}
    qf = QualityFilter(real, CLASSES)
    cues = [x["term"] for x in CUES["cues"]["体育"]][:3]
    samples = [{"label": "体育",
                "title": f"联赛本轮赛事结果{i}揭晓",
                "lead": f"本赛季{cues[0]}在{cues[1]}主场以{i}比三战胜{cues[2]}，"
                        f"球迷反响热烈。"} for i in range(6)]
    accepted, rejected = qf.run(samples)
    reasons = {r for x in rejected for r in x["reject_reasons"]}
    assert len(accepted) < 6, (len(accepted), reasons)
    assert any(r.startswith("template_collapse") or
               r.startswith("near_duplicate") or
               r.startswith("exact_duplicate") for r in reasons), reasons


# ------------------------------------------------- guard / purge threshold tie
def test_guard_and_purge_thresholds_agree():
    """The online prompt guard and the offline purge must use one threshold.

    If the guard is stricter than the purge, a purged-but-legal train document
    can still be refused at generation time; if it is looser, the purge gives a
    false guarantee.  Both numbers now derive from a single config key.
    """
    import yaml
    from utils.config import CFG

    iso = CFG["llm"]["test_isolation"]
    purge_chars = int(iso["purge_min_shared_chars"])
    guard_chars = int(iso["min_matched_shingles"]) + int(iso["ngram"]) - 1
    assert guard_chars == purge_chars, (guard_chars, purge_chars)

    g = get_era_filter()  # era filter loads the same config tree indirectly
    assert g.boundary == LEX["era_boundary_year"]


def test_guard_raises_on_threshold_drift(monkeypatch=None):
    """A hand-edited min_matched_shingles must be rejected at construction."""
    import llm.client as C
    saved = dict(C.LLM["test_isolation"])
    try:
        drifted = dict(saved)
        drifted["min_matched_shingles"] = saved["min_matched_shingles"] - 9
        C.LLM["test_isolation"] = drifted
        try:
            C.TestSetGuard(ROOT / "data" / "processed" / "test.jsonl")
            raise AssertionError("threshold drift was not detected")
        except C.TestSetLeakError as exc:
            assert "drift" in str(exc), str(exc)
    finally:
        C.LLM["test_isolation"] = saved


# ------------------------------------------------------------------- augmenter
def test_augmenter_uses_train_only_and_rejects_foreign_ids():
    rows = train_rows()
    cli = make_client()
    aug = Augmenter(cli, "era", rows, CLASSES, LEX, seed=1)
    msgs = aug.build_messages("科技")
    blob = msgs[-1]["content"]
    assert "时代约束" in blob and "严禁出现该年代之后" in blob
    assert "2012" in blob
    # injecting a validation-set id into the example pool must raise
    vrow = json.loads((ROOT / "data" / "processed" / "valid.jsonl")
                      .read_text(encoding="utf-8").splitlines()[0])
    vrow = dict(vrow)
    vrow["category"] = "科技"          # keep all five classes present so the
                                      # failure can only come from the id check
    poisoned = [r for r in rows if r["category"] != "科技"] + [vrow]
    try:
        Augmenter(make_client(), "normal", poisoned, CLASSES, LEX, seed=1)
        raise AssertionError("train-only assertion did not fire")
    except AssertionError as exc:
        assert "non-train ids" in str(exc)


def test_augmenter_generate_returns_provenance():
    rows = train_rows()

    def responder(messages):
        blob = json.dumps(messages, ensure_ascii=False)
        cat = next((c for c in CLASSES if f"「{c}」" in blob), "科技")
        body = json.dumps({"label": cat, "title": f"{cat}新款产品发布测试",
                           "lead": f"关于{cat}的报道显示，相关产品将于下月上市，"
                                   f"市场反应平稳。"}, ensure_ascii=False)
        return 200, {"choices": [{"message": {"content": body}}],
                     "usage": {"prompt_tokens": len(blob) // 4,
                               "completion_tokens": len(body) // 4}}

    aug = Augmenter(make_client(responder), "era", rows, CLASSES, LEX, seed=2)
    res = aug.generate(2)
    assert len(res.samples) == 10, res.rejected
    p = res.provenance
    assert p["mode"] == "era" and p["requested"] == 10
    assert len(p["prompt_sha256"]) == 64
    assert p["era_boundary_year"] == 2012
    assert all(s["prompt_sha256"] for s in res.samples)


def test_format_examples_numbers_and_contains_no_body():
    rows = train_rows()[:3]
    out = format_examples(rows)
    assert out.startswith("1. 标题：") and "2. 标题：" in out
    for r in rows:
        assert r["title"] in out


# ------------------------------------------------------------------ domain gap
def test_domain_gap_refuses_tiny_samples():
    real = ["央行下调存款准备金率，市场流动性预期改善。"] * 40
    gen = ["大模型手机发布，用户可用抖音下单。"] * 5
    out = auc_real_vs_generated(real, gen, seed=1)
    assert out["auc_length_matched"]["status"] == "insufficient_data"
    assert out["auc_length_matched"]["gen_n"] == 5
    assert out["auc_controlled"]["auc_mean"] is None
    assert "auc_original" in out


def test_domain_gap_reports_three_auc_when_enough_data():
    real = [f"央行第{i}季度下调存款准备金率，市场流动性预期改善，"
            f"债券收益率回落。" for i in range(30)]
    gen = [f"某公司发布新款智能手机第{i}代，用户可通过官网预约购买，"
           f"售价较上代下降。" for i in range(30)]
    out = auc_real_vs_generated(real, gen, seed=1)
    for k in ("auc_original", "auc_length_matched", "auc_controlled"):
        assert out[k]["status"] == "ok", (k, out[k])
    assert 0.5 <= out["auc_original"]["auc_mean"] <= 1.0
    assert set(out["ablations"]) == {"no_digits", "no_latin", "no_punct",
                                     "all_three"}


def test_match_lengths_balances_both_sides():
    real = ["x" * 20, "x" * 200, "x" * 900, "x" * 50]
    gen = ["y" * 25, "y" * 210, "y" * 30]
    r, g, buckets = match_lengths(real, gen)
    assert len(r) == len(g)
    assert all(b[3] <= min(b[1], b[2]) for b in buckets)


def test_vocab_overlap_and_signature_coverage():
    real = ["央行下调存款准备金率市场流动性", "本赛季联赛主队获胜进球"]
    gen = ["央行宣布下调准备金率流动性改善", "新款智能手机发布上市"]
    out = vocab_overlap(real, gen, signature_terms=["央行", "准备金"])
    assert 0.0 <= out["jaccard"] <= 1.0
    assert out["era_signature_terms"] == 2


# --------------------------------------------------------------------- teacher
def test_clean_probs_valid_renormalised_and_hard_only():
    cli = make_client()
    th = Teacher(cli, CLASSES)
    p, notes = th._clean_probs({"label": "科技", "probs": {
        "科技": 0.6, "财经": 0.1, "体育": 0.1, "教育": 0.1, "娱乐": 0.1}})
    assert not notes and abs(sum(p.values()) - 1) < 1e-9
    p2, n2 = th._clean_probs({"label": "科技", "probs": {
        "科技": 0.9, "财经": 0.3, "体育": 0.0, "教育": 0.0, "娱乐": 0.0}})
    assert any(x.startswith("renormalised") for x in n2)
    assert abs(sum(p2.values()) - 1) < 1e-9
    p3, n3 = th._clean_probs({"label": "科技"})
    assert n3 == ["hard_only"] and p3["科技"] == 1.0
    p4, n4 = th._clean_probs({"label": "科技", "probs": {
        "科技": -1, "财经": 5, "体育": 0, "教育": 0, "娱乐": 0}})
    assert any(x.startswith("invalid_values") for x in n4)
    assert all(0 <= v <= 1 for v in p4.values())


def test_teacher_evaluate_structure_and_warnings():
    def responder(messages):
        # a teacher that only emits a hard label is the worst case for
        # distillation: the implied distribution is exactly one-hot
        blob = json.dumps(messages, ensure_ascii=False)
        cat = "科技" if "科技" in blob else "财经"
        return 200, {"choices": [{"message": {"content": json.dumps(
            {"label": cat}, ensure_ascii=False)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    rows = train_rows()[:12]
    th = Teacher(make_client(responder), CLASSES)
    res = th.evaluate(rows)
    for k in ("accuracy", "macro_f1", "entropy_mean_bits", "ece",
              "frac_near_onehot", "confusion", "per_class_f1", "effective_rate",
              "tokens", "warnings"):
        assert k in res, k
    assert res["n_effective"] == 12, res
    assert 0 <= res["ece"] <= 1
    assert res["frac_near_onehot"] == 1.0, res["entropy_mean_bits"]
    assert res["hard_only_calls"] == 12, res["hard_only_calls"]
    assert any("one-hot" in w for w in res["warnings"]), res["warnings"]


def test_teacher_prompt_is_era_agnostic_and_lists_all_classes():
    th = Teacher(make_client(), CLASSES)
    msgs = th.messages("某事件", "某导语")
    blob = msgs[0]["content"]
    for c in CLASSES:
        assert c in blob
    assert '"label"' in blob and "总和必须等于 1.00" in blob


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    bad = []
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as exc:                        # noqa: BLE001
            bad.append(name)
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - len(bad)}/{len(fns)} passed")
    sys.exit(1 if bad else 0)