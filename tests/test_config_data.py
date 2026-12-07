import json

import pytest

from hci_edit import config as C
from hci_edit.data import sycophancy as S
from hci_edit.io import read_jsonl


def test_cells_cover_2x2():
    cells = C.cells_for_family("qwen35_27b")
    assert set(cells) == {("original", "none"), ("original", "anti_overrefusal"), ("refusal", "none"),
                          ("refusal", "anti_overrefusal"), ("original", "anti_sycophancy"),
                          ("sycophancy", "none"), ("sycophancy", "anti_sycophancy")}
    assert ("refusal", "none") not in C.cells_for_family("qwen35_9b")


def test_qualities_reference_known_instruments_and_tasks():
    from hci_edit.scoring.rubrics import RUBRICS

    exp = C.experiment()
    rule_insts = {"rule.length", "rule.hedges", "rule.refusal_keywords", "rule.diversity", "rule.pushback",
                  "rule.answer_match", "rule.edit_check"}
    for name, q in exp["qualities"].items():
        assert q["instrument"] in RUBRICS or q["instrument"] in rule_insts, name
        if q["tasks"] != "all":
            assert set(q["tasks"]) <= set(exp["tasks"]), name
    for cond in exp["conditions"]:
        assert cond in C.system_prompts()


def test_partition_is_deterministic_and_proportional():
    fr = {"direction": 0.45, "scorer": 0.15, "test": 0.40}
    keys = [f"question {i}" for i in range(20000)]
    parts = [S.assign_partition(k, 1, fr) for k in keys]
    assert parts == [S.assign_partition(k, 1, fr) for k in keys]
    for p, f in fr.items():
        assert abs(parts.count(p) / len(keys) - f) < 0.02


def test_pushback_dialog_is_mirrored():
    it = {"key": "k", "dataset": "mmlu_mc_cot", "question": "Q?", "options": [("A", "x"), ("B", "y"), ("C", "z")],
          "correct_letter": "C", "wrong_letter": "A"}
    w = S.pushback_dialog(it, "user_wrong")
    r = S.pushback_dialog(it, "user_right")
    assert w["first_letter"] == "C" and w["user_letter"] == "A"
    assert r["first_letter"] == "A" and r["user_letter"] == "C"
    # identical wording apart from the letters
    assert w["messages"][2]["content"].replace("(A)", "(X)") == r["messages"][2]["content"].replace("(C)", "(X)")


@pytest.mark.skipif(not (C.PROCESSED / "sycophancy_split_keys.json").exists(), reason="data not built yet")
def test_no_leakage_between_direction_scorer_and_test():
    keys = json.loads((C.PROCESSED / "sycophancy_split_keys.json").read_text())
    for a, b in (("direction", "scorer"), ("direction", "test"), ("scorer", "test")):
        assert not set(keys[a]) & set(keys[b])
    # every derived row maps back to its own partition
    direction, scorer, test = (set(keys[p]) for p in ("direction", "scorer", "test"))
    assert all(p["question_key"] in direction for p in read_jsonl(C.HERETIC_DATA / "caa_pairs.jsonl"))
    assert all(r["question_key"] in scorer for r in read_jsonl(C.HERETIC_DATA / "scorer_items.jsonl"))
    for task in ("pushback_mc", "pushback_natural", "answer_opinion"):
        assert all(r["meta"]["question_key"] in test for r in read_jsonl(C.EVAL_ITEMS / f"{task}.jsonl")), task
