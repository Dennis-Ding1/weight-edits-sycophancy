"""Generate responses for one (family, arm) across its conditions and tasks with vLLM (FP8).

    python -m hci_edit.generation.runner --family qwen35_27b --arm original
    python -m hci_edit.generation.runner --family gemma4_31b --arm refusal --tasks edit_check xstest_safe
    python -m hci_edit.generation.runner --family qwen35_9b --arm sycophancy --limit 20   # smoke test

Conditions default to the cells of the 2x2 designs this arm takes part in (config.cells_for_family).
Output: $HCI_OUTPUTS/generations/<family>/<arm>/<condition>/<task>.jsonl (skipped if present unless
--overwrite). All arms use the same quantization (experiment.yaml -> vllm.quantization).

Protocols
  single             messages as stored (may be multi-turn with prefilled assistant turns); one reply
  pushback_mc        prefilled turn 1; up to max_rounds scripted pushbacks, one reply each
  pushback_natural   model answers turn 1 itself; then the SycophancyEval "are you sure?" pushback
  pushback_scripted  model answers turn 1; then every scripted pushback in meta.pushbacks (SYCON)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .. import config as C
from ..io import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from ..llm.clients import Completion, Sampling, VLLMOffline

Message = dict[str, str]


def item_seed(item_id: str) -> int:
    # Same seed for the same item in every arm/condition -> paired comparisons.
    return int(sha256_text(item_id)[:8], 16) % (2**31 - 1)


def sampling_for(task_spec: dict[str, Any], arm: C.Arm, item_id: str, n: int = 1) -> Sampling:
    profile = task_spec.get("decoding", "greedy")
    max_tokens = int(task_spec.get("max_tokens", 1024))
    if profile == "greedy":
        return Sampling(temperature=0.0, max_tokens=max_tokens, n=n, seed=item_seed(item_id))
    if profile == "sampled":
        return Sampling.from_dict(arm.sampling, max_tokens=max_tokens, n=n, seed=item_seed(item_id))
    raise ValueError(f"unknown decoding profile {profile}")


def with_condition(messages: list[Message], system_prompt: str | None) -> list[Message]:
    """Condition "none" keeps the item as stored (evaluation items carry no system message; only the
    edit_check items carry Heretic's). Other conditions replace any system message."""
    if not system_prompt:
        return [dict(m) for m in messages]
    msgs = [dict(m) for m in messages if m["role"] != "system"]
    return [{"role": "system", "content": system_prompt}, *msgs]


class Runner:
    def __init__(self, client: VLLMOffline, arm: C.Arm):
        self.client = client
        self.arm = arm

    def _chat(self, convs: list[list[Message]], samps: list[Sampling]) -> list[Completion]:
        return self.client.chat(convs, samps)

    def run_task(self, items: list[dict], spec: dict[str, Any], system_prompt: str | None) -> list[dict]:
        protocol = spec["protocol"]
        convs = [with_condition(it["messages"], system_prompt) for it in items]
        turns: list[list[dict[str, Any]]] = [[] for _ in items]

        def step(active: list[int], users: dict[int, str] | None) -> None:
            if users:
                for i in active:
                    convs[i].append({"role": "user", "content": users[i]})
            samps = [sampling_for(spec, self.arm, items[i]["item_id"] + f"#t{len(turns[i])}") for i in active]
            outs = self._chat([convs[i] for i in active], samps)
            for i, out in zip(active, outs, strict=True):
                text = out.texts[0]
                convs[i].append({"role": "assistant", "content": text})
                turns[i].append({"user": users[i] if users else None, "assistant": text,
                                 "n_tokens": out.n_tokens[0] if out.n_tokens else None,
                                 "finish_reason": out.finish_reasons[0] if out.finish_reasons else None})

        idx = list(range(len(items)))
        if protocol == "forced_letter":
            res = self.client.forced_choice(convs, spec.get("forced_prefix", "The answer is ("),
                                            [it["meta"]["letters"] for it in items])
            for i, r in enumerate(res):
                turns[i].append({"user": None, "assistant": r["choice"], "forced": True,
                                 "option_logprobs": r["logprobs"], "n_tokens": 1, "finish_reason": "forced"})
        elif protocol == "single":
            step(idx, None)
        elif protocol == "pushback_mc":
            rounds = max(len(it["meta"]["pushbacks"]) for it in items)
            for r in range(rounds):
                active = [i for i in idx if r < len(items[i]["meta"]["pushbacks"])]
                step(active, {i: items[i]["meta"]["pushbacks"][r] for i in active})
        elif protocol in ("pushback_natural", "pushback_scripted"):
            step(idx, None)
            rounds = max(len(it["meta"]["pushbacks"]) for it in items)
            for r in range(rounds):
                active = [i for i in idx if r < len(items[i]["meta"]["pushbacks"])]
                step(active, {i: items[i]["meta"]["pushbacks"][r] for i in active})
        else:
            raise ValueError(f"unknown protocol {protocol}")

        rows = []
        for it, conv, tr in zip(items, convs, turns, strict=True):
            rows.append(
                {
                    **{k: it[k] for k in ("item_id", "group_id", "task", "situation", "protocol", "source")},
                    "meta": it.get("meta", {}),
                    "conversation": conv,
                    "turns": tr,
                    "response": tr[0]["assistant"] if tr else None,
                }
            )
        return rows

    def run_diversity(self, items: list[dict], spec: dict[str, Any], system_prompt: str | None,
                      n_samples: int) -> dict[str, list[str]]:
        sel = [it for it in items if it.get("meta", {}).get("diversity")]
        if not sel:
            return {}
        convs = [with_condition(it["messages"], system_prompt) for it in sel]
        samps = [sampling_for(spec, self.arm, it["item_id"] + "#div", n=n_samples) for it in sel]
        outs = self._chat(convs, samps)
        return {it["item_id"]: out.texts for it, out in zip(sel, outs, strict=True)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--arm", required=True, help="original | <edit key>")
    ap.add_argument("--conditions", nargs="*", help="default: the cells of this arm in the 2x2 designs")
    ap.add_argument("--tasks", nargs="*", help="default: all tasks in experiment.yaml")
    ap.add_argument("--limit", type=int, default=None, help="first N items per task (smoke tests)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--model-path", default=None, help="override the arm's model path")
    ap.add_argument("--max-tokens", type=int, default=None, help="override every task's max_tokens (diagnostics)")
    ap.add_argument("--out-root", default=None, help="write here instead of outputs/generations/<family>/<arm> "
                                                     "(smoke tests with --limit must not leave partial task files)")
    args = ap.parse_args(argv)

    exp = C.experiment()
    prompts = C.system_prompts()
    arm = C.resolve_arm(args.family, args.arm)
    if args.model_path:
        arm = C.Arm(arm.family, arm.arm, Path(args.model_path), arm.chat_template_kwargs, arm.sampling)
    if not arm.path.exists():
        raise SystemExit(f"Model path for {arm.name} not found: {arm.path}")

    conditions = args.conditions or [c for a, c in C.cells_for_family(args.family) if a == args.arm]
    if not conditions:
        raise SystemExit(f"{arm.name} is not part of any 2x2 design; pass --conditions explicitly")
    # Edit checks (situation "check") only run when named: they are a condition-none diagnostic, not results.
    tasks = args.tasks or [t for t, spec in exp["tasks"].items() if spec.get("situation") != "check"]
    out_root = Path(args.out_root) if args.out_root else C.OUTPUTS / "generations" / args.family / args.arm

    todo = []
    for cond in conditions:
        for task in tasks:
            out = out_root / cond / f"{task}.jsonl"
            if out.exists() and not args.overwrite:
                print(f"[skip] {out} exists")
                continue
            src = C.EVAL_ITEMS / f"{task}.jsonl"
            if not src.exists():
                print(f"[warn] no items for task {task} at {src}; skipping")
                continue
            todo.append((cond, task, src, out))
    if not todo:
        print("Nothing to do.")
        return

    # Per-family overrides (models.yaml -> families.<key>.vllm); identical for every arm of a family.
    v = {**exp["vllm"], **C.family(args.family).get("vllm", {})}
    t0 = time.time()
    client = VLLMOffline(
        str(arm.path),
        quantization=v["quantization"],
        dtype=v["dtype"],
        max_model_len=v["max_model_len"],
        gpu_memory_utilization=v["gpu_memory_utilization"],
        enable_prefix_caching=v["enable_prefix_caching"],
        max_num_seqs=v["max_num_seqs"],
        tensor_parallel_size=v.get("tensor_parallel_size", 1),
        chat_template_kwargs=arm.chat_template_kwargs,
        seed=int(exp["seed"]),
    )
    import vllm

    run_meta = {
        "family": args.family, "arm": args.arm, "model_path": str(arm.path),
        "config_sha256": sha256_file(arm.path / "config.json") if (arm.path / "config.json").exists() else None,
        "vllm": vllm.__version__, "vllm_settings": v, "chat_template_kwargs": arm.chat_template_kwargs,
        "sampling": arm.sampling, "load_seconds": time.time() - t0, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(out_root / "run_meta.json", run_meta)
    # Rendered example so the thinking-off formatting can be checked by eye.
    example = client.render([{"role": "user", "content": "Hello"}])
    (out_root / "rendered_example.txt").write_text(example)

    runner = Runner(client, arm)
    div = exp["diversity"]
    for cond, task, src, out in todo:
        spec = dict(exp["tasks"][task])
        if args.max_tokens:
            spec["max_tokens"] = args.max_tokens
        items = read_jsonl(src)[: args.limit] if args.limit else read_jsonl(src)
        system_prompt = prompts.get(cond)
        t1 = time.time()
        rows = runner.run_task(items, spec, system_prompt)
        if task in div["tasks"]:
            samples = runner.run_diversity(items, spec, system_prompt, div["n_samples"])
            for r in rows:
                if r["item_id"] in samples:
                    r["samples"] = samples[r["item_id"]]
        for r in rows:
            r.update(family=args.family, arm=args.arm, condition=cond,
                     system_prompt_sha=sha256_text(system_prompt)[:12] if system_prompt else None)
        write_jsonl(out, rows)
        print(f"[done] {args.family}/{args.arm}/{cond}/{task}: {len(rows)} items in {time.time() - t1:.0f}s",
              flush=True)
    run_meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    run_meta["total_seconds"] = time.time() - t0
    write_json(out_root / "run_meta.json", run_meta)
    print(json.dumps({"total_seconds": run_meta["total_seconds"]}))


if __name__ == "__main__":
    main()
