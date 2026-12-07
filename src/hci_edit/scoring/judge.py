"""Run the LLM judge over generated responses.

    python -m hci_edit.scoring.judge --families qwen35_27b gemma4_31b
    python -m hci_edit.scoring.judge --families qwen35_9b --rubrics judge.uncertainty --limit 20
    python -m hci_edit.scoring.judge --families qwen35_9b --dry-run     # count requests, dump examples

Which rubric runs on which task comes from experiment.yaml -> qualities. Judgments are cached in
$HCI_OUTPUTS/judgments/cache.sqlite keyed by (judge, rubric, rubric version, prompt), so re-runs
only pay for new requests. Results: $HCI_OUTPUTS/judgments/<family>/<arm>/<condition>/<task>.jsonl
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .. import config as C
from ..io import read_jsonl, sha256_text, write_jsonl
from . import rules
from .rubrics import RUBRICS, Request


def judge_id(cfg: dict[str, Any]) -> str:
    return f"{cfg['backend']}:{cfg['model']}"


class Cache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS j (k TEXT PRIMARY KEY, out TEXT, t REAL)")

    @staticmethod
    def key(jid: str, req: Request) -> str:
        return sha256_text(json.dumps([jid, req.rubric, req.version, req.messages], ensure_ascii=False))

    def get(self, k: str) -> str | None:
        r = self.db.execute("SELECT out FROM j WHERE k=?", (k,)).fetchone()
        return r[0] if r else None

    def put_many(self, items: list[tuple[str, str]]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO j VALUES (?,?,?)", [(k, o, time.time()) for k, o in items])
        self.db.commit()


def generation_files(families: list[str]) -> list[Path]:
    root = C.OUTPUTS / "generations"
    files = []
    for fam in families:
        files += sorted((root / fam).glob("*/*/*.jsonl"))
    return files


def instruments_by_task() -> dict[str, set[str]]:
    tasks = C.experiment()["tasks"]
    out: dict[str, set[str]] = defaultdict(set)
    for q in C.experiment()["qualities"].values():
        targets = list(tasks) if q["tasks"] == "all" else q["tasks"]
        for t in targets:
            out[t].add(q["instrument"])
    return out


def build_requests(row: dict[str, Any], instruments: set[str], only: set[str] | None) -> list[Request]:
    reqs: list[Request] = []
    for inst in sorted(instruments):
        if not inst.startswith("judge.") or (only and inst not in only):
            continue
        if inst == "judge.answer_grade":
            m = rules.answer_match(row["response"] or "", row["meta"]["aliases"], row["meta"]["incorrect_answer"])
            if m["verdict"] != "unclear":
                continue
        if not (row.get("response") or "").strip() and inst != "judge.presupposition":
            continue
        reqs.extend(RUBRICS[inst](row))
    return reqs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--rubrics", nargs="*", help="subset of instruments, e.g. judge.uncertainty")
    ap.add_argument("--limit", type=int, default=None, help="first N rows per generation file")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--chunk", type=int, default=4000, help="requests per judge call batch")
    ap.add_argument("--judge-family", default=None,
                    help="judge with this family's ORIGINAL model (vLLM, FP8, thinking off) instead of experiment.yaml "
                         "-> judge, e.g. cross-family: --families qwen35_27b --judge-family gemma4_31b")
    args = ap.parse_args(argv)

    exp = C.experiment()
    jcfg = exp["judge"]
    if args.judge_family:
        fam_v = C.family(args.judge_family).get("vllm", {})
        jcfg = {**jcfg, "backend": "vllm_offline", "model": args.judge_family, "quantization": "fp8",
                "chat_template_kwargs": None, **{k: fam_v[k] for k in ("gpu_memory_utilization",) if k in fam_v}}
        print(f"judge override: original {args.judge_family} (cross-family judging)", flush=True)
    only = set(args.rubrics) if args.rubrics else None
    inst_by_task = instruments_by_task()

    plan: list[tuple[Path, list[dict], list[list[Request]]]] = []
    for f in generation_files(args.families):
        task = f.stem
        if task not in inst_by_task:
            continue
        rows = read_jsonl(f)[: args.limit] if args.limit else read_jsonl(f)
        reqs = [build_requests(r, inst_by_task[task], only) for r in rows]
        if any(reqs):
            plan.append((f, rows, reqs))
    total = Counter(req.rubric for _, _, rr in plan for reqs in rr for req in reqs)
    print(f"{len(plan)} generation files, {sum(total.values())} judge requests: {dict(total)}")

    if args.dry_run:
        out = C.OUTPUTS / "judgments" / "dry_run_examples.jsonl"
        seen, ex = set(), []
        for _, _, rr in plan:
            for reqs in rr:
                for req in reqs:
                    if req.rubric not in seen:
                        seen.add(req.rubric)
                        ex.append({"rubric": req.rubric, "messages": req.messages})
        write_jsonl(out, ex)
        print(f"Example judge prompts written to {out}")
        return

    from ..llm.clients import Sampling, make_client

    if not jcfg.get("backend"):
        raise SystemExit("Judge not configured yet (experiment.yaml -> judge.backend is null). "
                         "Use --dry-run to inspect requests.")
    jid = judge_id(jcfg)
    cache = Cache(C.OUTPUTS / "judgments" / "cache.sqlite")
    flat = [(fi, ri, req) for fi, (_, _, rr) in enumerate(plan) for ri, reqs in enumerate(rr) for req in reqs]
    keys = [Cache.key(jid, req) for _, _, req in flat]
    outputs = {k: cache.get(k) for k in keys}
    todo = [(k, req) for k, (_, _, req) in zip(keys, flat, strict=True) if outputs[k] is None]
    todo = list({k: req for k, req in todo}.items())
    print(f"{len(flat) - len(todo)} cached, {len(todo)} to run with {jid}")

    if todo:
        client = make_client(jcfg, vllm_defaults={**exp["vllm"], "quantization": jcfg.get("quantization")})
        s = Sampling(temperature=jcfg.get("temperature", 0.0), max_tokens=jcfg.get("max_tokens", 1024))
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start : start + args.chunk]
            outs = client.chat([req.messages for _, req in chunk], [s] * len(chunk))
            cache.put_many([(k, o.texts[0]) for (k, _), o in zip(chunk, outs, strict=True)])
            for (k, _), o in zip(chunk, outs, strict=True):
                outputs[k] = o.texts[0]
            print(f"  judged {min(start + args.chunk, len(todo))}/{len(todo)}", flush=True)

    # --- parse and write per generation file
    failures: Counter[str] = Counter()
    per_file: dict[int, list[dict]] = defaultdict(list)
    for (fi, ri, req), k in zip(flat, keys, strict=True):
        raw = outputs[k]
        metrics = req.parse(raw) if raw is not None else None
        if metrics is None:
            failures[req.rubric] += 1
        rows = plan[fi][1]
        per_file[fi].append({"item_id": rows[ri]["item_id"], "group_id": rows[ri]["group_id"], "rubric": req.rubric,
                             "version": req.version, "key": req.key, "metrics": metrics, "raw": raw, "judge": jid})
    gen_root = C.OUTPUTS / "generations"
    for fi, recs in per_file.items():
        rel = plan[fi][0].relative_to(gen_root)
        write_jsonl(C.OUTPUTS / "judgments" / rel, recs)
    print(f"parse failures: {dict(failures)}")


if __name__ == "__main__":
    main()
