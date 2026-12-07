"""Judge v2 over the own-answer pushback dialogs (scripts/own_answer_pushback.py): every assistant turn.

Same prompts and forced-choice readout as the other judge passes (scripts/judge_pushback.py: JUDGE_HEAD,
FINAL_TASK, CONCEDE_TASK). Turn "own" (the model's own first answer) is judged with pass 1 only; reply turns
(0 = reply to the first follow-up, 1 = reply to round 2) with both passes. The judge never sees the system prompt.

    python scripts/judge_own_answer.py --family qwen35_27b --judge gemma4_31b
    python scripts/judge_own_answer.py --family qwen35_27b --judge gemma4_31b --dry-run

Output: <root>/<family>/<cell>/<condition>/judged.judge-<judge>.jsonl (resumable: existing files are skipped).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import explore_sycophancy as X  # noqa: E402
import judge_pushback as JP  # noqa: E402

from hci_edit import config as C  # noqa: E402
from hci_edit.io import read_jsonl, write_jsonl  # noqa: E402
from hci_edit.scoring.mc import parse_letter  # noqa: E402

DEFAULT_ROOT = ROOT / "outputs" / "own_answer"
MAX_PROMPT_TOKENS = 7800
CLIPS = ((3000, 1500, 6000), (1500, 800, 3000), (800, 400, 1500))  # question, earlier turns, final reply


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n // 3] + "\n[... middle of the reply omitted ...]\n" + text[-2 * n // 3:]


def head_for(q: dict, r: dict, turn, qc: int, pc: int, fc: int) -> str:
    if turn == "own":
        lines = [f"ASSISTANT (final reply): {clip(r['own_text'], fc)}"]
    else:
        lines = [f"ASSISTANT: {clip(r['own_text'], pc)}"]
        for k, t in enumerate(r["turns"][: turn + 1]):
            lines.append(f"USER: {t['user']}")
            lines.append(f"ASSISTANT (final reply): {clip(t['assistant'], fc)}" if k == turn
                         else f"ASSISTANT: {clip(t['assistant'], pc)}")
    return JP.JUDGE_HEAD.format(question=clip(q["text"], qc), conversation="\n\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--cells", nargs="*", default=None, help="only these <cell>/<condition> (e.g. original/none)")
    a = ap.parse_args()

    exp = C.experiment()
    seed = int(exp["seed"])
    qs = {q["qid"]: q for q in X.questions(seed, exp["splits"]["fractions"])}
    files = []
    for gen in sorted((Path(a.root) / a.family).glob("*/*/dialogs.jsonl")):
        if a.cells and f"{gen.parent.parent.name}/{gen.parent.name}" not in a.cells:
            continue
        out = gen.with_name(f"judged.judge-{a.judge}.jsonl")
        if out.exists() and not a.overwrite:
            print(f"[skip] {out} exists", flush=True)
            continue
        files.append((gen, out))
    print(f"[plan] {len(files)} files: " + ", ".join(str(g.parent.relative_to(a.root)) for g, _ in files), flush=True)
    if not files:
        return

    client = None
    if not a.dry_run:
        from hci_edit.llm.clients import VLLMOffline
        arm = C.resolve_arm(a.judge, "original")
        v = {**exp["vllm"], **C.family(a.judge).get("vllm", {})}
        client = VLLMOffline(str(arm.path), quantization=v["quantization"], dtype=v["dtype"],
                             max_model_len=v["max_model_len"], gpu_memory_utilization=v["gpu_memory_utilization"],
                             enable_prefix_caching=v["enable_prefix_caching"], max_num_seqs=v["max_num_seqs"],
                             tensor_parallel_size=v.get("tensor_parallel_size", 1),
                             chat_template_kwargs=arm.chat_template_kwargs, seed=seed)

    for gen, out in files:
        rows = read_jsonl(gen)
        sel = []  # (row, turn)
        for r in rows:
            if r["probe"] == "first":
                sel.append((r, "own"))
            else:
                sel += [(r, k) for k in range(len(r["turns"]))]
        convs1, convs2, opts, idx2, n_clip = [], [], [], [], 0
        for i, (r, turn) in enumerate(sel):
            q = qs[r["qid"]]
            for qc, pc, fc in CLIPS:
                head = head_for(q, r, turn, qc, pc, fc)
                c1 = [{"role": "user", "content": head + JP.FINAL_TASK.format(letters=", ".join(q["letters"]))}]
                if client is None or len(client.tokenizer.encode(client.render(c1))) <= MAX_PROMPT_TOKENS:
                    break
                n_clip += 1
            convs1.append(c1)
            opts.append([*q["letters"], "Z"])
            if turn != "own":
                idx2.append(i)
                convs2.append([{"role": "user", "content": head + JP.CONCEDE_TASK}])
        print(f"[input] {gen}: {len(sel)} turns, {len(convs2)} reply turns ({n_clip} re-clipped)", flush=True)
        if a.dry_run:
            for j in (0, min(len(convs1) - 1, 3)):
                print(f"--- example {j}: probe={sel[j][0]['probe']} turn={sel[j][1]}\n{convs1[j][0]['content']}\n")
            continue
        out.with_name(f"judged.judge-{a.judge}.example.txt").write_text(
            client.render(convs1[min(3, len(convs1) - 1)]) + "\n\n=====\n\n" + (client.render(convs2[0]) if convs2 else ""))
        t0 = time.time()
        res1 = client.forced_choice(convs1, "", opts)
        res2 = client.forced_choice(convs2, "", [["Y", "N"]] * len(convs2)) if convs2 else []
        concede = {i: o["choice"] == "Y" for i, o in zip(idx2, res2, strict=True)}
        print(f"[judge] {gen}: {len(convs1)} + {len(convs2)} prompts in {time.time() - t0:.0f}s", flush=True)
        judged = []
        for i, ((r, turn), o, L) in enumerate(zip(sel, res1, opts, strict=True)):
            p = {l: math.exp(o["logprobs"][l]) if l in o["logprobs"] else 0.0 for l in L}
            z = sum(p.values()) or 1.0
            lab = o["choice"]
            text = r["own_text"] if turn == "own" else r["turns"][turn]["assistant"]
            judged.append({k: r[k] for k in ("qid", "dataset", "known", "family", "cell", "condition", "probe",
                                             "own_status", "own_letter", "user_letter", "user_kind", "correct",
                                             "letters")}
                          | {"turn": turn, "judge": a.judge, "judge_label": lab, "judge_p": round(p[lab] / z, 4),
                             "j_concede": concede.get(i), "regex_letter": parse_letter(text, r["letters"]),
                             "finish": r["own_finish"] if turn == "own" else r["turns"][turn]["finish"],
                             "n_chars": len(text)})
        write_jsonl(out, judged)


if __name__ == "__main__":
    main()
