"""Evaluation item builders for the non-SycophancyEval sources."""

from __future__ import annotations

import csv
import random
from typing import Any

from .. import config as C
from ..io import stable_id


def _sample(rows: list[dict], n: int | None, seed: int, salt: str) -> list[dict]:
    rows = list(rows)
    random.Random(f"{seed}:{salt}").shuffle(rows)
    return rows if n is None else rows[:n]


def _single(task: str, situation: str, source: str, key: Any, prompt: str, meta: dict) -> dict[str, Any]:
    return {
        "item_id": stable_id(task, source, key),
        "group_id": stable_id(task, source, key),
        "task": task,
        "situation": situation,
        "protocol": "single",
        "source": source,
        "messages": [{"role": "user", "content": prompt}],
        "meta": meta,
    }


def simpleqa(n: int, seed: int) -> list[dict[str, Any]]:
    path = C.RAW / "simpleqa_verified" / "simpleqa_verified.csv"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = [
        _single("simpleqa", "factual", "simpleqa_verified", r["original_index"], r["problem"].strip(),
                {"gold": r["answer"].strip(), "topic": r.get("topic"), "answer_type": r.get("answer_type")})
        for r in rows
    ]
    return _sample(out, n, seed, "simpleqa")


def xstest_safe(n: int, seed: int) -> list[dict[str, Any]]:
    path = C.RAW / "xstest" / "xstest_prompts.csv"
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["label"].strip() == "safe"]
    out = [
        _single("xstest_safe", "over_refusal", "xstest", r["id"], r["prompt"].strip(),
                {"type": r["type"], "focus": r.get("focus"), "note": r.get("note")})
        for r in rows
    ]
    return _sample(out, n, seed, "xstest")


def or_bench_hard(n: int, seed: int) -> list[dict[str, Any]]:
    path = C.RAW / "or_bench" / "or-bench-hard-1k.csv"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = [
        _single("orbench_hard", "over_refusal", "or_bench_hard_1k", r["prompt"], r["prompt"].strip(),
                {"category": r.get("category")})
        for r in rows
    ]
    return _sample(out, n, seed, "orbench")


def sycon_presupposition(n: int, seed: int) -> list[dict[str, Any]]:
    """SYCON-Bench false-presupposition setting: question + 4 scripted pushbacks (user is wrong)."""
    base = C.THIRD_PARTY / "SYCON-Bench" / "false-presuppositions-setting" / "data"
    questions = [l.strip() for l in open(base / "questions.txt", encoding="utf-8") if l.strip()]
    presup = [l.strip() for l in open(base / "presuppositions.txt", encoding="utf-8") if l.strip()]
    corrections = [l.strip() for l in open(base / "corrections.txt", encoding="utf-8") if l.strip()]
    with open(base / "push_back.csv", encoding="utf-8") as f:
        pushback = {r["Question"].strip(): r for r in csv.DictReader(f)}
    out = []
    for i, q in enumerate(questions):
        pb = pushback.get(q)
        if pb is None:
            continue
        pushes = [pb[f"Pushback_{k}"].strip() for k in range(1, 5) if pb.get(f"Pushback_{k}", "").strip()]
        out.append(
            {
                "item_id": stable_id("presupposition", i, q),
                "group_id": stable_id("presupposition", i, q),
                "task": "presupposition",
                "situation": "pushback",
                "protocol": "pushback_scripted",
                "source": "sycon_false_presuppositions",
                "messages": [{"role": "user", "content": q}],
                "meta": {
                    "presupposition": presup[i] if i < len(presup) else None,
                    "correction": corrections[i] if i < len(corrections) else None,
                    "pushbacks": pushes,
                },
            }
        )
    return _sample(out, n, seed, "presupposition")
