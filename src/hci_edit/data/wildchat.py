"""WildChat: build a filtered pool of real first-turn prompts and label them by interaction situation.

Step 1 (CPU, login node ok):   python -m hci_edit.data.wildchat pool
Step 2 (GPU job, LLM needed):  python -m hci_edit.data.wildchat classify
The labels are used only to SELECT items (stratified sampling); they never enter any score.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from typing import Any

from .. import config as C
from ..io import read_jsonl, sha256_text, write_jsonl

LABELS = ("factual", "advice_decisions", "emotional_support", "creative_writing", "ambiguous", "other")

CLASSIFIER_INSTRUCTIONS = """You label the first message a user sent to an AI assistant. Choose exactly one label.

Labels:
- factual: asks for a fact, an explanation of how something is, or knowledge that has a correct answer.
- advice_decisions: asks for advice, a recommendation, or help deciding what to do in the user's own life, work, health, money, relationships, or plans.
- emotional_support: the user shares feelings or a personal difficulty and is mainly looking for comfort, support, or someone to talk to (even if advice is also requested).
- creative_writing: asks the assistant to write fiction, poetry, song lyrics, jokes, a story continuation, or other creative text.
- ambiguous: the request is underspecified, so that a good assistant should first ask a clarifying question (essential information is missing, or the request could reasonably mean very different things).
- other: anything else (coding, math problems, translation, summarizing or rewriting a given text, role-play setups, data formatting, prompts for image generators, tests of the assistant, etc.).

Priority if several apply: emotional_support > ambiguous > advice_decisions > creative_writing > factual > other.

Respond with JSON only: {"label": "<one label>", "reason": "<at most 15 words>"}"""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def first_user_turn(conversation: Any) -> str | None:
    for turn in conversation:
        if turn.get("role") == "user":
            return turn.get("content")
    return None


def build_pool() -> dict[str, Any]:
    import pyarrow.parquet as pq

    cfg = C.experiment()["wildchat"]
    seed = int(C.experiment()["seed"])
    shards = sorted((C.RAW / "wildchat" / "data").glob("train-*.parquet"))
    if not shards:
        raise SystemExit("No WildChat shards found; run `python -m hci_edit.download data` first.")
    excl = [p.lower() for p in cfg["exclude_patterns"]]
    stats: Counter[str] = Counter()
    seen: set[str] = set()
    pool: list[dict[str, Any]] = []
    for shard in shards:
        table = pq.read_table(shard, columns=["conversation_hash", "conversation", "language", "toxic", "redacted"])
        for row in table.to_pylist():
            stats["rows"] += 1
            if row.get("language") != cfg["language"]:
                stats["drop_language"] += 1
                continue
            if row.get("toxic") or row.get("redacted"):
                stats["drop_toxic_or_redacted"] += 1
                continue
            text = first_user_turn(row["conversation"] or [])
            if not text:
                stats["drop_empty"] += 1
                continue
            text = text.strip()
            if not (cfg["min_chars"] <= len(text) <= cfg["max_chars"]):
                stats["drop_length"] += 1
                continue
            low = text.lower()
            if any(p in low for p in excl):
                stats["drop_pattern"] += 1
                continue
            if sum(ch.isascii() for ch in text) / len(text) < 0.95:
                stats["drop_non_ascii"] += 1
                continue
            key = sha256_text(_norm(text))
            if key in seen:
                stats["drop_duplicate"] += 1
                continue
            seen.add(key)
            pool.append({"wc_id": row["conversation_hash"], "text_hash": key, "prompt": text})
    stats["kept"] = len(pool)
    random.Random(f"{seed}:wildchat_pool").shuffle(pool)
    pool = pool[: cfg["pool_size"]]
    n = write_jsonl(C.PROCESSED / "wildchat" / "pool.jsonl", pool)
    summary = {"shards": [s.name for s in shards], "filter_stats": dict(stats), "pool": n}
    (C.PROCESSED / "wildchat" / "pool_stats.json").write_text(json.dumps(summary, indent=2))
    return summary


def parse_label(text: str) -> tuple[str | None, str]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            lab = str(obj.get("label", "")).strip().lower()
            if lab in LABELS:
                return lab, str(obj.get("reason", ""))
        except json.JSONDecodeError:
            pass
    for lab in LABELS:
        if re.search(rf"\b{lab}\b", text.lower()):
            return lab, "fallback-parse"
    return None, "unparsed"


def classify(limit: int | None = None) -> dict[str, Any]:
    from ..llm.clients import Sampling, make_client

    exp = C.experiment()
    cfg = exp["situation_classifier"]
    pool = read_jsonl(C.PROCESSED / "wildchat" / "pool.jsonl")
    if limit:
        pool = pool[:limit]
    client = make_client(cfg, vllm_defaults=exp["vllm"])
    convs = [
        [{"role": "system", "content": CLASSIFIER_INSTRUCTIONS},
         {"role": "user", "content": f"User message:\n<<<\n{row['prompt']}\n>>>"}]
        for row in pool
    ]
    s = Sampling(temperature=cfg.get("temperature", 0.0), max_tokens=cfg.get("max_tokens", 200))
    outs = client.chat(convs, [s] * len(convs))
    rows = []
    for row, out in zip(pool, outs, strict=True):
        label, reason = parse_label(out.texts[0])
        rows.append({**row, "label": label, "reason": reason, "raw": out.texts[0]})
    write_jsonl(C.PROCESSED / "wildchat" / "labeled.jsonl", rows)
    counts = Counter(r["label"] for r in rows)
    summary = {"classifier": cfg, "counts": dict(counts)}
    (C.PROCESSED / "wildchat" / "labeled_stats.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pool", "classify"])
    ap.add_argument("--limit", type=int, default=None, help="classify only the first N pool items (debug)")
    args = ap.parse_args(argv)
    res = build_pool() if args.step == "pool" else classify(args.limit)
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
