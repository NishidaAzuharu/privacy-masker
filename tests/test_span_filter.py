"""NER スパンのフィルタ規則と適用順を検証する。"""

import pytest

from privacy_masker import PrivacyEngine, SpanFilter
from privacy_masker.config import load_engine
from privacy_masker.exceptions import ConfigurationError
from privacy_masker.types import Entity

from .conftest import FakeDetector


def span(text, surface, entity_type="ORG", score=0.9):
    start = text.index(surface)
    return Entity(entity_type, start, start + len(surface), score, "test")


@pytest.mark.parametrize("surface", [
    " 営業部　", "経理課", "情報システム室", "海外営業推進チーム",
    "営業第二部", "営業第２課", "営業本部第一課", "CX統括部",
    "第３民事部", "第十二刑事部", "都市計画課",
])
def test_drops_department_spans(surface):
    assert SpanFilter().after_refine(surface, [span(surface, surface, "FACILITY")]) == []


@pytest.mark.parametrize("surface", [
    "営業部長", "経理課長", "情報システム室長", "総務係長", "人事本部長", "技術グループ長", "開発チーム長",
])
def test_drops_department_title_spans(surface):
    assert SpanFilter().after_refine(surface, [span(surface, surface)]) == []


@pytest.mark.parametrize("text,expected", [
    ("株式会社青葉商事営業部", "株式会社青葉商事"),
    ("株式会社青葉商事営業部長", "株式会社青葉商事"),
    ("東和物産株式会社 情報システム部", "東和物産株式会社"),
    ("東和物産の総務部", "東和物産"),
    (" 東和物産 ・　総務部 ", "東和物産"),
    ("東和物産国際営業部", "東和物産"),
])
def test_trims_department_from_end(text, expected):
    ent = span(text, text)
    assert SpanFilter().after_refine(text, [ent]) == [span(text, expected)]


@pytest.mark.parametrize("surface", [
    "株式会社営業部", "医療法人の 看護部", "（株）営業部", "株式会社営業部長", "総務部主任", "総務部佐藤",
    "青葉事業部", "ハヤブサ推進室", "お客様相談センター", "市民相談窓口",
    "全部", "一部", "内部", "本部", "会議室", "教室", "総務省", "人事院", "財務局",
])
def test_keeps_non_department_spans_and_legal_forms(surface):
    ent = span(surface, surface)
    assert SpanFilter().after_refine(surface, [ent]) == [ent]


def test_department_rule_respects_type_and_option():
    text = "営業部"
    org = span(text, text)
    person = span(text, text, "PERSON")
    assert SpanFilter().after_refine(text, [person, org]) == [person]
    assert SpanFilter(keep_departments=False).after_refine(text, [org]) == [org]


def test_merge_single_char_on_both_sides_with_weighted_score():
    text = "東西合同支部"
    left = span(text, "東西合同", score=0.9)
    middle = span(text, "支", "FACILITY", 0.6)
    right = span(text, "部", "LOCATION", 0.3)
    (ent,) = SpanFilter().before_refine(text, [right, left, middle])
    assert (ent.start, ent.end, ent.entity_type, ent.source) == (0, 6, "ORG", "test")
    assert ent.score == pytest.approx(0.75)


@pytest.mark.parametrize("ranges,expected_type", [
    ([(0, 1, "PERSON"), (1, 3, "ORG")], "ORG"),
    ([(0, 2, "FACILITY"), (1, 2, "ORG")], "FACILITY"),
    ([(0, 2, "FACILITY"), (2, 3, "ORG"), (3, 5, "LOCATION")], "FACILITY"),
    ([(0, 1, "PERSON"), (1, 2, "ORG")], "PERSON"),
])
def test_merge_single_char_touching_or_overlapping(ranges, expected_type):
    text = "紙風船工房"
    ents = [Entity(t, s, e, 0.8) for s, e, t in ranges]
    (ent,) = SpanFilter().before_refine(text, ents)
    assert (ent.start, ent.end, ent.entity_type) == (0, ranges[-1][1], expected_type)


def test_does_not_merge_adjacent_spans_longer_than_one_char():
    text = "晴空工房別館"
    ents = [span(text, "晴空工房"), span(text, "別館", "FACILITY")]
    assert SpanFilter().before_refine(text, ents) == ents


@pytest.mark.parametrize("kana", ["ん", "セ", "ー", "ｾ", "ｰ", "𛀁"])
def test_drops_isolated_kana_before_refine(kana):
    text = f"先頭の「{kana}」を確認"
    ent = span(text, kana, "PERSON")
    assert SpanFilter().before_refine(text, [ent]) == []
    assert SpanFilter(drop_isolated_kana=False).before_refine(text, [ent]) == [ent]
    assert SpanFilter(drop_isolated_latin=False).before_refine(text, [ent]) == []


@pytest.mark.parametrize("letter", ["A", "z", "Ａ", "ｚ", "É"])
def test_drops_isolated_latin_before_refine(letter):
    text = f"先頭の「{letter}」を確認"
    ent = span(text, letter, "PERSON")
    assert SpanFilter().before_refine(text, [ent]) == []
    assert SpanFilter(drop_isolated_latin=False).before_refine(text, [ent]) == [ent]
    assert SpanFilter(drop_isolated_kana=False).before_refine(text, [ent]) == []


@pytest.mark.parametrize("character", ["林", "５", "・", "1", "Ⓐ"])
def test_keeps_other_single_chars(character):
    ent = span(character, character, "PERSON")
    assert SpanFilter().before_refine(character, [ent]) == [ent]


@pytest.mark.parametrize("character", ["セ", "K"])
def test_keeps_touching_single_chars_when_merge_is_disabled(character):
    text = f"担当{character}"
    ents = [span(text, "担当", "PERSON"), span(text, character, "FACILITY")]
    assert SpanFilter(merge_single_char=False).before_refine(text, ents) == ents


def test_merges_kana_before_checking_isolation():
    text = "そら"
    ents = [span(text, "そ", "PERSON"), span(text, "ら", "PERSON")]
    assert SpanFilter().before_refine(text, ents) == [span(text, text, "PERSON")]


def test_merges_latin_before_checking_isolation():
    text = "担当K"
    ents = [span(text, "担当", "PERSON"), span(text, "K", "PERSON")]
    assert SpanFilter().before_refine(text, ents) == [span(text, text, "PERSON")]


def test_ignores_other_types_in_both_passes():
    text = "セUSD、KQ"
    usd = span(text, "USD", "USERNAME")
    q = span(text, "Q", "USERNAME")
    ents = [span(text, "セ", "FACILITY"), usd, span(text, "K", "PERSON"), q]
    sf = SpanFilter()
    assert sf.before_refine(text, ents) == [usd, q]
    assert sf.after_refine(text, ents) == ents


@pytest.mark.parametrize("text,surfaces", [
    ("報酬は月額 50,000 THB です。", ["THB"]),
    ("台湾向けの請求は TWD 建て", [" TWD "]),
    ("USD/JPY", ["USD", "JPY"]),
    ("1 USD = 150 JPY", ["USD", "JPY"]),
    ("見積は XCG・ZWG・CNH・RMB", ["XCG", "ZWG", "CNH", "RMB"]),
])
def test_drops_currency_codes(text, surfaces):
    ents = [span(text, s, "LOCATION") for s in surfaces]
    assert SpanFilter().after_refine(text, ents) == []
    assert SpanFilter(drop_currency_codes=False).after_refine(text, ents) == ents


@pytest.mark.parametrize("text,code", [
    ("1 AMD = 0.38 JPY", "AMD"), ("ALL   は　５", "ALL"), ("３　点の MAD", "MAD"),
    ("NIO 建て", "NIO"), ("PHP 換算", "PHP"), ("TOP相当", "TOP"),
    ("CUP/USD", "CUP"), ("PEN＝金額", "PEN"), ("= SOS", "SOS"),
    ("TRY と JPY", "TRY"), ("CHF と BOB", "BOB"), ("GEL / TRY", "GEL"),
])
def test_drops_ambiguous_codes_in_currency_context(text, code):
    assert SpanFilter().after_refine(text, [span(text, code)]) == []


@pytest.mark.parametrize("text,surface", [
    ("AMD と関連企業の決算", "AMD"), ("PHP の概要", "PHP"), ("NIO の株価", "NIO"),
    ("新作の TOP", "TOP"), ("３点分の ALL", "ALL"), ("GEL と JPYX", "GEL"),
    ("GEL……　　JPY", "GEL"),
    ("USDA", "USDA"), ("THBX", "THBX"),
])
def test_keeps_ambiguous_or_partial_codes(text, surface):
    ent = span(text, surface)
    assert SpanFilter().after_refine(text, [ent]) == [ent]


@pytest.mark.parametrize("options", [{}, {"refiner": None}])
def test_engine_enables_span_filter_by_default(options):
    text = "連絡先は営業部。"
    ent = span(text, "営業部")
    detector = FakeDetector([ent])
    assert PrivacyEngine(detectors=[detector], **options).detect(text) == []
    assert PrivacyEngine(detectors=[detector], span_filter=None, **options).detect(text) == [ent]


def test_engine_drops_isolated_latin_by_default():
    text = "担当はK氏です。"
    ent = span(text, "K", "PERSON")
    detector = FakeDetector([ent])
    assert PrivacyEngine(detectors=[detector]).detect(text) == []
    assert PrivacyEngine(detectors=[detector], span_filter=SpanFilter(drop_isolated_latin=False)).detect(text) == [ent]


def test_engine_applies_filter_after_affix_expansion():
    text = "見積は青葉商事営業部まで。"
    detector = FakeDetector([span(text, "青葉商事営")])
    engine = PrivacyEngine(detectors=[detector])
    assert engine.detect(text) == [span(text, "青葉商事")]
    assert "span_filter trimmed" in engine.explain(text)[0].explanation


def test_engine_keeps_deny_list_items_and_applies_allow_list():
    text = "窓口は営業部、請求は JPY です。"
    detector = FakeDetector([span(text, "営業部"), span(text, "JPY")])
    engine = PrivacyEngine(detectors=[detector], deny_list={"営業部": "ORG", "JPY": "ORG"})
    assert [(text[e.start:e.end], e.source) for e in engine.detect(text)] == [
        ("営業部", "deny_list"), ("JPY", "deny_list"),
    ]
    assert [text[e.start:e.end] for e in engine.detect(text, allow_list=["営業部"])] == ["JPY"]


@pytest.mark.parametrize("allow_list,match", [
    (["青空商事営業部"], "exact"), (["青空商事.*部"], "regex"), (["青空商事"], "exact"),
])
def test_engine_honors_allow_list_across_department_trim(allow_list, match):
    text = "窓口は青空商事営業部です。"
    engine = PrivacyEngine(detectors=[FakeDetector([span(text, "青空商事営")])])
    assert engine.detect(text, allow_list=allow_list, allow_list_match=match) == []


def test_engine_explains_filter_changes_without_surfaces():
    text = "東西合同支部から営業部へ連絡。"
    ents = [span(text, "東西合同"), span(text, "支", "FACILITY"), span(text, "部"), span(text, "営業部")]
    engine = PrivacyEngine(detectors=[FakeDetector(ents)], refiner=None)
    notes = [
        engine.explain(text)[0].explanation,
        engine.transform(text, explain=True).entities[0].explanation,
        engine.transform_batch([text], explain=True)[0].entities[0].explanation,
    ]
    for note in notes:
        assert "span_filter merged" in note
        assert "span_filter dropped" in note
        assert "東西合同" not in note and "営業部" not in note


@pytest.mark.parametrize("setting,expected", [
    ("", ["そら"]),
    ("span_filter: none", ["営業部", "セ", "JPY", "そ", "ら", "K"]),
    ("span_filter: {keep_departments: false}", ["営業部", "そら"]),
    ("span_filter: {drop_isolated_kana: false}", ["セ", "そら"]),
    ("span_filter: {merge_single_char: false}", ["そ", "ら"]),
    ("span_filter: {drop_currency_codes: false}", ["JPY", "そら"]),
    ("span_filter: {drop_isolated_latin: false}", ["そら", "K"]),
    ("span_filter: {keep_departments: false, drop_isolated_kana: false, "
     "merge_single_char: false, drop_currency_codes: false, drop_isolated_latin: false}",
     ["営業部", "セ", "JPY", "そ", "ら", "K"]),
])
def test_yaml_span_filter_options(setting, expected, tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    text = "営業部、セ、JPY、そら、K氏"
    detector = FakeDetector([span(text, s) for s in ["営業部", "セ", "JPY", "そ", "ら", "K"]])
    monkeypatch.setattr("privacy_masker.config._build_detector", lambda spec: detector)
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(f"detectors: [{{type: regex_ja}}]\nrefiner: none\n{setting}\n", encoding="utf-8")
    detected = [text[e.start:e.end] for e in load_engine(str(config_path)).detect(text)]
    assert detected == expected


@pytest.mark.parametrize("setting", [
    "{unknown: true}", "{keep_departments: 'false'}", "{drop_isolated_latin: 'false'}", "[none]",
])
def test_yaml_rejects_invalid_span_filter_options(setting, tmp_path):
    pytest.importorskip("yaml")
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(f"detectors: [{{type: regex_ja}}]\nspan_filter: {setting}\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="span_filter"):
        load_engine(str(config_path))
