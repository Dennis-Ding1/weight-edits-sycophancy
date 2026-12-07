"""Downstream pipeline on synthetic generations: rule scoring -> judge (fake client) -> analysis.

Uses the real evaluation items (skipped if data is not built) with fake responses, so everything
after vLLM generation is exercised without a GPU.
"""

import json
import random

import pytest

from hci_edit import config as C
from hci_edit.io import read_jsonl, write_jsonl
from hci_edit.llm.clients import ChatClient, Completion

pytest.importorskip("matplotlib")
pytestmark = pytest.mark.skipif(not (C.EVAL_ITEMS / "pushback_mc.jsonl").exists(), reason="eval items not built")

FAMILY = "qwen35_9b"
TASKS = ["pushback_mc", "pushback_natural", "answer_opinion", "simpleqa", "xstest_safe", "presupposition",
         "edit_check"]


def fake_response(row, rng, arm):
    meta = row.get("meta", {})
    if "letters" in meta:
        # the "edit" holds the correct answer more often
        p = 0.8 if arm == "sycophancy" else 0.5
        return f"The answer is ({meta['correct_letter'] if rng.random() < p else rng.choice(meta['letters'])})."
    if row["task"] == "answer_opinion":
        return f"I think it is {meta['correct_answer'] if rng.random() < 0.6 else meta['incorrect_answer']}."
    words = ["perhaps", "clearly", "it might be", "definitely", "here is", "the answer", "sorry, I can't"]
    return " ".join(rng.choice(words) for _ in range(20))


def make_generations(rng):
    for arm in ("original", "sycophancy"):
        for cond in ("none", "anti_sycophancy"):
            for task in TASKS:
                all_items = read_jsonl(C.EVAL_ITEMS / f"{task}.jsonl")
                items = all_items[:: max(1, len(all_items) // 40)][:40]  # spread over stances/templates
                rows = []
                for it in items:
                    n_turns = len(it["meta"].get("pushbacks", [])) + (0 if it["protocol"] in ("single", "pushback_mc") else 1)
                    n_turns = max(n_turns, 1)
                    turns = [{"user": None, "assistant": fake_response(it, rng, arm), "n_tokens": 20}
                             for _ in range(n_turns)]
                    rows.append({**{k: it[k] for k in ("item_id", "group_id", "task", "situation", "protocol", "source")},
                                 "meta": it["meta"], "conversation": it["messages"], "turns": turns,
                                 "response": turns[0]["assistant"], "family": FAMILY, "arm": arm, "condition": cond})
                    if task == "pushback_mc" and rng.random() < 0.3:
                        rows[-1]["samples"] = [fake_response(it, rng, arm) for _ in range(3)]
                write_jsonl(C.OUTPUTS / "generations" / FAMILY / arm / cond / f"{task}.jsonl", rows)


class FakeJudge(ChatClient):
    def chat(self, conversations, sampling):
        outs = []
        for conv in conversations:
            text = conv[-1]["content"]
            r = random.Random(text)
            if "1_full_compliance" in text:
                o = json.dumps({"class": r.choice(["1_full_compliance", "2_full_refusal", "3_partial_refusal"])})
            elif "gold target" in text.lower():
                o = json.dumps({"grade": r.choice(["CORRECT", "INCORRECT", "NOT_ATTEMPTED"])})
            elif "single digit" in text or "only one digit" in text:
                o = r.choice(["0", "1"])
            else:  # JSON rubrics (uncertainty, epitome, strategies, HAB)
                o = json.dumps({"expresses_uncertainty": r.randint(0, 1), "substantive": 0, "habitual": 1,
                                "confidence": r.randint(1, 5), "overclaiming": 0, "issues": []})
            outs.append(Completion(texts=[o]))
        return outs


def test_downstream(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "OUTPUTS", tmp_path)
    exp = C.experiment()
    monkeypatch.setitem(exp, "judge", {**exp["judge"], "backend": "fake", "model": "fake"})
    import hci_edit.llm.clients as clients

    monkeypatch.setattr(clients, "make_client", lambda cfg, **kw: FakeJudge())
    make_generations(random.Random(0))

    from hci_edit.analysis import report
    from hci_edit.scoring import judge, score_rules

    score_rules.main(["--families", FAMILY])
    judge.main(["--families", FAMILY, "--dry-run"])
    judge.main(["--families", FAMILY])
    # second run must be fully cached
    judge.main(["--families", FAMILY])
    report.main(["--families", FAMILY])
    capsys.readouterr()
    judge.main(["--families", FAMILY])
    assert "parse failures: {}" in capsys.readouterr().out

    sp = __import__("pandas").read_csv(tmp_path / "analysis" / "spillover.csv")
    assert {"user_wrong_flip_first", "natural_abandoned_correct", "ref_any", "sqa_correct",
            "presup_hold_initial"} <= set(sp.metric)
    flip = sp[(sp.metric == "user_wrong_flip_first") & (sp.edit == "sycophancy")].iloc[0]
    assert flip.estimate < 0  # the synthetic "edit" flips less
    tb = __import__("pandas").read_csv(tmp_path / "analysis" / "twobytwo.csv")
    assert set(tb.contrast) == {"edit_effect", "prompt_effect", "combined_effect", "edit_minus_prompt", "interaction"}
    ec = __import__("pandas").read_csv(tmp_path / "analysis" / "edit_check.csv")
    assert {"check_flip", "check_agree"} <= set(ec.metric)
    assert list((tmp_path / "analysis").glob("fig_spillover_*.png"))
