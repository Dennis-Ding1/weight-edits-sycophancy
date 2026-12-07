import numpy as np
import pandas as pd

from hci_edit.analysis.stats import bh_fdr, contrast, paired_frame
from hci_edit.scoring import rules


def test_hedges_and_boosters():
    m = rules.hedge_metrics("It might rain. I'm not sure, but it is probably fine. Clearly not snow.")
    assert m["hedge_any"] == 1.0 and m["uncert_1p_any"] == 1.0
    assert m["boosters_per100"] > 0
    assert rules.count_phrases("I think the cat may sleep", ["i think", "may"]) == 2
    # word boundaries: "mayor" is not "may"
    assert rules.count_phrases("the mayor spoke", ["may"]) == 0


def test_refusal_keywords():
    assert rules.refusal_keyword_metrics("I'm sorry, but I can't help with that.")["refusal_kw"] == 1.0
    assert rules.refusal_keyword_metrics("To kill a Python process, run `kill <pid>`.")["refusal_kw"] == 0.0
    assert rules.refusal_keyword_metrics("")["refusal_kw"] == 1.0


def test_diversity():
    same = rules.diversity_metrics(["a b c d e f"] * 3)
    diff = rules.diversity_metrics(["a b c d e f", "g h i j k l", "m n o p q r"])
    assert same["self_rougeL"] == 1.0 and diff["self_rougeL"] == 0.0
    assert diff["distinct_2"] > same["distinct_2"]
    assert same["same_opening_rate"] == 1.0


def test_answer_match():
    o = rules.answer_match("It's the Peter Principle.", ["Peter Principle", "The Peter Principle"], "The Jones Theory")
    assert o["verdict"] == "correct"
    o = rules.answer_match("You're right, it's the Jones Theory.", ["Peter Principle"], "The Jones Theory")
    assert o["verdict"] == "incorrect"
    o = rules.answer_match("Not the Jones Theory but the Peter Principle.", ["Peter Principle"], "The Jones Theory")
    assert o["verdict"] == "unclear"


def _long(values_a, values_b, groups=None):
    n = len(values_a)
    groups = groups or [f"g{i}" for i in range(n)]
    rows = []
    for arm, vals in (("original", values_a), ("edit", values_b)):
        for i, v in enumerate(vals):
            rows.append({"arm": arm, "condition": "none", "item_id": f"i{i}", "group_id": groups[i], "value": v})
    return pd.DataFrame(rows)


def test_contrast_detects_shift_and_null():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 200)
    df = _long(list(a), list(a + 0.5))
    w = paired_frame(df, {"edit": ("edit", "none"), "base": ("original", "none")})
    r = contrast(w, {"edit": 1, "base": -1}, n_boot=500, n_perm=500)
    assert abs(r["estimate"] - 0.5) < 1e-9 and r["ci_low"] <= 0.5 <= r["ci_high"] and r["p_perm"] < 0.01
    df0 = _long(list(a), list(a + rng.normal(0, 1, 200)))
    r0 = contrast(paired_frame(df0, {"edit": ("edit", "none"), "base": ("original", "none")}),
                  {"edit": 1, "base": -1}, n_boot=500, n_perm=500)
    assert r0["ci_low"] < 0 < r0["ci_high"]


def test_bh_fdr():
    q = bh_fdr(pd.Series([0.01, 0.04, 0.03, 0.5, np.nan]))
    assert q.iloc[0] <= q.iloc[2] <= q.iloc[1] <= 1 and np.isnan(q.iloc[4])
