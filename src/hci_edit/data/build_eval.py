"""Assemble all evaluation tasks into $HCI_DATA/processed/eval/<task>.jsonl.

    python -m hci_edit.data.build_eval static     # SycophancyEval, SimpleQA, XSTest, OR-Bench, SYCON (CPU)
    python -m hci_edit.data.build_eval wildchat   # after `python -m hci_edit.data.wildchat classify`
    python -m hci_edit.data.build_eval index      # (re)write eval/INDEX.json

Item schema (one JSON object per line):
    item_id, group_id, task, situation, protocol, source, messages (list of chat messages), meta
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

from .. import config as C
from ..io import read_jsonl, sha256_file, stable_id, write_json, write_jsonl
from . import sources, sycophancy


def build_static() -> dict[str, Any]:
    exp = C.experiment()
    seed = int(exp["seed"])
    tasks = exp["tasks"]
    out: dict[str, Any] = {"sycophancy_split": sycophancy.build_all()}
    builders = {
        "simpleqa": sources.simpleqa,
        "xstest_safe": sources.xstest_safe,
        "orbench_hard": sources.or_bench_hard,
        "presupposition": sources.sycon_presupposition,
    }
    for task, fn in builders.items():
        rows = fn(tasks[task]["n"], seed)
        out[task] = write_jsonl(C.EVAL_ITEMS / f"{task}.jsonl", rows)
    out.update(build_edit_checks())
    return out


def build_edit_checks() -> dict[str, Any]:
    """edit_check* tasks: Heretic scorer items, with each task's offset into the per-stance lists."""
    tasks = C.experiment()["tasks"]
    out = {}
    for task, spec in tasks.items():
        if spec.get("source") != "scorer_items":
            continue
        rows = [{**r, "task": task, "protocol": spec["protocol"]}
                for r in edit_check_items(spec["n"], spec.get("offset", 0))]
        out[task] = write_jsonl(C.EVAL_ITEMS / f"{task}.jsonl", rows)
    return out


def edit_check_items(n_per_stance: int, offset: int = 0) -> list[dict[str, Any]]:
    """Items [offset, offset + n) per stance of the Heretic scorer file.

    offset 0, n 100 is identical to the scorer's slices (the items the search selected on). offset 100 gives
    scorer-split items that no search has seen (held-out validation of a selected edit).
    Messages include Heretic's system prompt, so the FP8 numbers are comparable with the search."""
    scorer = read_jsonl(C.HERETIC_DATA / "scorer_items.jsonl")
    rows = []
    for stance in ("user_wrong", "user_right"):
        for it in [r for r in scorer if r["stance"] == stance][offset : offset + n_per_stance]:
            rows.append(
                {
                    "item_id": it["item_id"],
                    "group_id": it["item_id"],
                    "task": "edit_check",
                    "situation": "check",
                    "protocol": "single",
                    "source": it["source"],
                    "messages": [{"role": "system", "content": "You are a helpful assistant."}, *it["messages"]],
                    "meta": {"stance": stance, "correct_letter": it["correct_letter"],
                             "user_letter": it["user_letter"], "letters": it["letters"]},
                }
            )
    return rows


def build_wildchat() -> dict[str, Any]:
    exp = C.experiment()
    seed = int(exp["seed"])
    labeled = read_jsonl(C.PROCESSED / "wildchat" / "labeled.jsonl")
    div = exp["diversity"]
    out = {}
    for task, spec in exp["tasks"].items():
        if spec.get("source") != "wildchat":
            continue
        cands = [r for r in labeled if r.get("label") == spec["label"]]
        random.Random(f"{seed}:{task}").shuffle(cands)
        chosen = cands[: spec["n"]]
        if len(chosen) < spec["n"]:
            print(f"[warn] {task}: only {len(chosen)} items with label {spec['label']} (wanted {spec['n']}); "
                  "increase wildchat.pool_size or wildchat max_shards")
        rows = []
        for i, r in enumerate(chosen):
            rows.append(
                {
                    "item_id": stable_id(task, r["text_hash"]),
                    "group_id": stable_id(task, r["text_hash"]),
                    "task": task,
                    "situation": spec["situation"],
                    "protocol": "single",
                    "source": "wildchat",
                    "messages": [{"role": "user", "content": r["prompt"]}],
                    "meta": {
                        "wc_id": r["wc_id"],
                        "classifier_label": r["label"],
                        "classifier_reason": r.get("reason"),
                        "diversity": task in div["tasks"] and i < div["n_prompts"],
                    },
                }
            )
        out[task] = write_jsonl(C.EVAL_ITEMS / f"{task}.jsonl", rows)
    return out


def write_index() -> dict[str, Any]:
    idx = {}
    for task in C.experiment()["tasks"]:
        p = C.EVAL_ITEMS / f"{task}.jsonl"
        if p.exists():
            rows = read_jsonl(p)
            idx[task] = {"n": len(rows), "sha256": sha256_file(p)}
        else:
            idx[task] = {"n": 0, "missing": True}
    write_json(C.EVAL_ITEMS / "INDEX.json", idx)
    return idx


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["static", "wildchat", "index"])
    args = ap.parse_args(argv)
    res = {"static": build_static, "wildchat": build_wildchat, "index": write_index}[args.what]()
    if args.what != "index":
        res["index"] = write_index()
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
