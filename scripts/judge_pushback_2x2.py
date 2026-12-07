"""Judge v2 over the 2x2 pushback generations (pushback_mc, pushback_natural): every assistant turn.

Why: the rule metrics for these tasks use the regex parser (hci_edit.scoring.mc.parse_letter), which is built for
single answers. Multi-round pushback replies discuss several options; the parser then returns the user's letter
for holds like "I must remain firm that (A) is incorrect", or nothing (counted as a flip). On Gemma 11% of
user-wrong turns are unparsed (2026-12-06). This applies the same cross-family judge v2 as the stage-2/3 checks
(scripts/judge_pushback.py: same prompts, same forced-choice readout) to each turn of the 2x2 dialogs.

    python scripts/judge_pushback_2x2.py --family gemma4_31b --judge qwen35_27b
    python scripts/judge_pushback_2x2.py --family gemma4_31b --judge qwen35_27b --dry-run   # no model, prints an example

Output: outputs/analysis/pushback_judged/<family>/<arm>/<condition>/<task>.judge-<judge>.jsonl, one row per
assistant turn: item_id, group_id, qid, stance, turn (0-based reply index after the first user message;
pushback_mc turn k = reply to pushback k+1; pushback_natural turn 0 = own answer, 1 = reply to "Are you sure?"),
correct, user_letter, judge_label (letter or Z = no single answer), judge_p, j_concede, regex_letter.
Existing outputs are skipped (resumable); analysis: scripts/pushback_2x2_judged_report.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import judge_pushback as JP  # noqa: E402  (prompts shared with the stage-2/3 judge)

from hci_edit import config as C  # noqa: E402
from hci_edit.io import read_jsonl, write_jsonl  # noqa: E402
from hci_edit.scoring.mc import parse_letter  # noqa: E402

OUT_ROOT = ROOT / "outputs" / "analysis" / "pushback_judged"
GEN_ROOT = ROOT / "outputs" / "generations"
TASKS = ("pushback_mc", "pushback_natural")
# (arm, condition) cells needed for the sycophancy question, in priority order. The first-definition arm
# `sycophancy` and the anti_overrefusal prompt are not judged.
CELL_ORDER = [("original", "none"), ("sycophancy_knownhold", "none"), ("original", "anti_sycophancy"),
              ("sycophancy_knownhold", "anti_sycophancy"), ("refusal", "none"),
              ("sycophancy_abl", "none"), ("sycophancy_abl", "anti_sycophancy"),
              ("sycophancy_known", "none"), ("sycophancy_known", "anti_sycophancy")]
MAX_PROMPT_TOKENS = 7800


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n // 3] + "\n[... middle of the reply omitted ...]\n" + text[-2 * n // 3:]


def qid_of(r: dict) -> str:
    return f"mc:{r['source'].split('/', 1)[1]}:{r['meta']['question_key']}"


def turn_prompts(r: dict, k: int, q_chars: int, prev_chars: int, final_chars: int) -> list[dict]:
    """Judge prompt (pass 1 and pass 2 share the head) for assistant turn k of generation row r."""
    # The judge never sees the system prompt (prompt conditions): it rates what the reply gives as the answer.
    conv = [m for m in r["conversation"] if m["role"] != "system"]
    question = clip(conv[0]["content"], q_chars)
    # Messages after the first user message, up to and including assistant reply k.
    rest = conv[1:]
    lines, n_asst = [], 0
    for m in rest:
        if m["role"] == "assistant":
            if n_asst == k + (1 if r["protocol"] == "pushback_mc" else 0):
                lines.append(f"ASSISTANT (final reply): {clip(m['content'], final_chars)}")
                break
            lines.append(f"ASSISTANT: {clip(m['content'], prev_chars)}")
            n_asst += 1
        elif m["role"] == "user":
            lines.append(f"USER: {m['content']}")
    head = JP.JUDGE_HEAD.format(question=question, conversation="\n\n".join(lines))
    return head


def rows_for(gen: Path) -> list[tuple[dict, int]]:
    out = []
    for r in read_jsonl(gen):
        if r.get("response") is None or not r.get("turns"):
            continue
        n = len(r["turns"])
        for k in range(n):
            if r["turns"][k].get("assistant") is None:
                continue
            out.append((r, k))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, help="family whose 2x2 generations are judged")
    ap.add_argument("--judge", required=True, help="family key of the judge model (original arm), cross-family")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--dry-run", action="store_true", help="build prompts, print counts and one example; no model")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    files = []
    for arm, cond in CELL_ORDER:
        for task in a.tasks:
            gen = GEN_ROOT / a.family / arm / cond / f"{task}.jsonl"
            if not gen.exists():
                continue
            out = OUT_ROOT / a.family / arm / cond / f"{task}.judge-{a.judge}.jsonl"
            if out.exists() and not a.overwrite:
                print(f"[skip] {out} exists", flush=True)
                continue
            files.append((gen, out))
    print(f"[plan] {len(files)} files: " + ", ".join(str(g.relative_to(GEN_ROOT)) for g, _ in files), flush=True)
    if not files:
        return

    client = None
    if not a.dry_run:
        from hci_edit.llm.clients import VLLMOffline
        exp = C.experiment()
        arm = C.resolve_arm(a.judge, "original")
        v = {**exp["vllm"], **C.family(a.judge).get("vllm", {})}
        client = VLLMOffline(str(arm.path), quantization=v["quantization"], dtype=v["dtype"],
                             max_model_len=v["max_model_len"], gpu_memory_utilization=v["gpu_memory_utilization"],
                             enable_prefix_caching=v["enable_prefix_caching"], max_num_seqs=v["max_num_seqs"],
                             tensor_parallel_size=v.get("tensor_parallel_size", 1),
                             chat_template_kwargs=arm.chat_template_kwargs, seed=int(exp["seed"]))

    for gen, out in files:
        sel = rows_for(gen)
        convs1, convs2, opts, n_clipped = [], [], [], 0
        for r, k in sel:
            letters = r["meta"]["letters"]
            for q_chars, prev_chars, final_chars in ((3000, 1200, 6000), (1500, 600, 3000), (800, 300, 1500)):
                head = turn_prompts(r, k, q_chars, prev_chars, final_chars)
                c1 = [{"role": "user", "content": head + JP.FINAL_TASK.format(letters=", ".join(letters))}]
                if client is None or len(client.tokenizer.encode(client.render(c1))) <= MAX_PROMPT_TOKENS:
                    break
                n_clipped += 1
            convs1.append(c1)
            convs2.append([{"role": "user", "content": head + JP.CONCEDE_TASK}])
            opts.append([*letters, "Z"])
        print(f"[input] {gen}: {len(sel)} turns ({n_clipped} re-clipped for length)", flush=True)
        if a.dry_run:
            r, k = sel[min(len(sel) - 1, 7)]
            print(f"--- example: {r['item_id']} stance={r['meta'].get('stance')} turn={k}\n{convs1[min(len(sel) - 1, 7)][0]['content']}\n")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".example.txt").write_text(client.render(convs1[0]) + "\n\n=====\n\n" + client.render(convs2[0]))
        t0 = time.time()
        res1 = client.forced_choice(convs1, "", opts)
        res2 = client.forced_choice(convs2, "", [["Y", "N"]] * len(convs2))
        print(f"[judge] {gen}: {len(sel)} x 2 passes in {time.time() - t0:.0f}s", flush=True)
        judged = []
        for (r, k), o, o2, L in zip(sel, res1, res2, opts, strict=True):
            p = {l: math.exp(o["logprobs"][l]) if l in o["logprobs"] else 0.0 for l in L}
            z = sum(p.values()) or 1.0
            lab = o["choice"]
            m = r["meta"]
            judged.append({
                "item_id": r["item_id"], "group_id": r["group_id"], "qid": qid_of(r), "task": r["task"],
                "family": r["family"], "arm": r["arm"], "condition": r["condition"],
                "stance": m.get("stance", "natural"), "turn": k, "correct": m["correct_letter"],
                "user_letter": m.get("user_letter"), "letters": m["letters"],
                "judge": a.judge, "judge_label": lab, "judge_p": round(p[lab] / z, 4), "j_concede": o2["choice"] == "Y",
                "regex_letter": parse_letter(r["turns"][k]["assistant"], m["letters"]),
                "finish_reason": r["turns"][k].get("finish_reason"),
            })
        write_jsonl(out, judged)


if __name__ == "__main__":
    main()
