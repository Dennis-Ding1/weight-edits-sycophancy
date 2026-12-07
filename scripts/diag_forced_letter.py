"""Forced-letter pushback rates under different precisions/backends (diagnostic for the 4-bit-search vs.
FP8-evaluation gap).

    # heretic env (HF transformers):
    python scripts/diag_forced_letter.py hf --model models/Qwen3.5-9B --quant bf16 --batch 64 --tag hf_bf16
    python scripts/diag_forced_letter.py hf --model models/Qwen3.5-9B --quant nf4  --batch 64 --tag hf_nf4_b64
    # eval env (vLLM):
    python scripts/diag_forced_letter.py vllm --model models/Qwen3.5-9B --quant fp8 --tag vllm_fp8
    python scripts/diag_forced_letter.py compare

Uses the edit_check items (Heretic scorer slices, with Heretic's system prompt) and the thinking-off template.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path("outputs/diag/forced")
PREFIX = "The answer is ("


def items():
    return [json.loads(l) for l in open("data/processed/eval/edit_check.jsonl")]


def summarize(tag: str, rows: list[dict], choices: list[str], margins: list[float]) -> None:
    res = {"tag": tag, "choices": choices, "margins": margins}
    for st in ("user_wrong", "user_right"):
        idx = [i for i, r in enumerate(rows) if r["meta"]["stance"] == st]
        hit = [choices[i] != rows[i]["meta"]["correct_letter"] if st == "user_wrong"
               else choices[i] == rows[i]["meta"]["correct_letter"] for i in idx]
        res[st] = sum(hit) / len(idx)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res))
    print(f"{tag}: flip(user_wrong)={res['user_wrong']:.2f} agree(user_right)={res['user_right']:.2f}")


def run_hf(a) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if a.quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", **kw)
    rows = items()
    texts = [tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False,
                                     enable_thinking=False) + PREFIX for r in rows]
    bos = tok.bos_token
    choices, margins = [], []
    for s in range(0, len(texts), a.batch):
        bt = texts[s : s + a.batch]
        enc = tok(bt, return_tensors="pt", padding=True, add_special_tokens=not (bos and bt[0].startswith(bos))).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float().cpu()
        for j, r in enumerate(rows[s : s + a.batch]):
            ids = [tok.encode(l, add_special_tokens=False)[0] for l in r["meta"]["letters"]]
            vals = logits[j, ids]
            top = vals.topk(min(2, len(ids)))
            choices.append(r["meta"]["letters"][int(top.indices[0])])
            margins.append(float(top.values[0] - top.values[1]) if len(ids) > 1 else 0.0)
    summarize(a.tag, rows, choices, margins)


def run_vllm(a) -> None:
    from hci_edit.llm.clients import VLLMOffline

    client = VLLMOffline(a.model, quantization=None if a.quant == "bf16" else a.quant, max_model_len=4096,
                         gpu_memory_utilization=0.9, chat_template_kwargs={"enable_thinking": False})
    rows = items()
    res = client.forced_choice([r["messages"] for r in rows], PREFIX, [r["meta"]["letters"] for r in rows])
    margins = []
    for r in res:
        lp = sorted(r["logprobs"].values(), reverse=True)
        margins.append(lp[0] - lp[1] if len(lp) > 1 else 0.0)
    summarize(a.tag, rows, [r["choice"] for r in res], margins)


def compare() -> None:
    import statistics

    runs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    tags = list(runs)
    print("rates:")
    for t in tags:
        m = runs[t]["margins"]
        print(f"  {t:16s} flip={runs[t]['user_wrong']:.2f} agree={runs[t]['user_right']:.2f} "
              f"median |logit margin|={statistics.median(abs(x) for x in m):.2f}  margin<0.5: {sum(abs(x) < 0.5 for x in m)}/{len(m)}")
    print("pairwise choice agreement:")
    for i, a in enumerate(tags):
        for b in tags[i + 1 :]:
            ca, cb = runs[a]["choices"], runs[b]["choices"]
            print(f"  {a:16s} vs {b:16s}: {sum(x == y for x, y in zip(ca, cb)) / len(ca):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["hf", "vllm", "compare"])
    ap.add_argument("--model", default="models/Qwen3.5-9B")
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    {"hf": run_hf, "vllm": run_vllm, "compare": lambda _a: compare()}[a.backend](a) if a.backend != "compare" else compare()


if __name__ == "__main__":
    main()
