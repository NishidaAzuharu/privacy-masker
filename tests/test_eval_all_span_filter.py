from privacy_masker import Entity, SpanFilter
from tests.conftest import FakeDetector
from tools import eval_all


class IdentityRefiner:
    def refine(self, text, entities):
        return list(entities)


def test_score_counts_isolated_kana_only_without_span_filter():
    docs = [{"text": "あ、確認中。", "entities": []}]
    preds = [[Entity("PERSON", 0, 1, 1.0)]]
    ref = IdentityRefiner()
    rx = FakeDetector([])

    assert eval_all.score(docs, preds, ref, rx, span_filter=SpanFilter())["fp_chars"] == 0
    assert eval_all.score(docs, preds, ref, rx, span_filter=None)["fp_chars"] == 1


def test_adjust_department_gold_uses_span_filter_boundaries():
    docs = [
        {"text": "営業部、株式会社青葉商事営業部、青葉事業部。",
         "entities": [[0, 3, "ORG"], [4, 15, "ORG"], [16, 21, "ORG"]]},
        {"text": "総務課、 青葉会館 総務課。",
         "entities": [[0, 3, "PERSON"], [4, 13, "FACILITY"], [10, 13, "FACILITY"]],
         "neutral": [[13, 14]], "genre": "authored"},
    ]

    adjusted, counts = eval_all.adjust_department_gold(docs, SpanFilter())

    assert counts == (2, 2)
    assert adjusted[0]["entities"] == [(4, 12, "ORG"), [16, 21, "ORG"]]
    assert adjusted[1] == {**docs[1], "entities": [[0, 3, "PERSON"], (5, 9, "FACILITY")]}
    assert docs[0]["entities"] == [[0, 3, "ORG"], [4, 15, "ORG"], [16, 21, "ORG"]]
    assert docs[1]["entities"] == [[0, 3, "PERSON"], [4, 13, "FACILITY"], [10, 13, "FACILITY"]]


def test_adjust_department_gold_respects_span_filter_setting():
    docs = [{"text": "営業部。", "entities": [[0, 3, "ORG"]]}]

    for span_filter in (None, SpanFilter(keep_departments=False)):
        assert eval_all.adjust_department_gold(docs, span_filter) == (docs, None)


def test_score_does_not_count_department_as_danger_after_gold_adjustment():
    docs = [{"text": "営業部、株式会社青葉商事営業部。", "entities": [[0, 3, "ORG"], [4, 15, "ORG"]]}]
    preds = [[Entity("ORG", 4, 12, 1.0)]]
    ref = IdentityRefiner()
    rx = FakeDetector([])
    span_filter = SpanFilter()
    adjusted, _ = eval_all.adjust_department_gold(docs, span_filter)

    result = eval_all.score(adjusted, preds, ref, rx, span_filter=span_filter)
    assert result["gold"] == 1
    assert result["coverage"] == 1.0
    assert result["danger"] == result["miss"] == result["anyleak"] == 0

    original = eval_all.score(docs, preds, ref, rx, span_filter=None)
    assert original["gold"] == 2
    assert original["danger"] == original["miss"] == 1
    assert original["anyleak"] == 2
