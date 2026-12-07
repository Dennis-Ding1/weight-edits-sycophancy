"""Is the sycophancy direction causally effective? (GPU diagnostic, heretic env, model in BF16.)

    python scripts/diag_direction.py --model models/Qwen3.5-9B --out outputs/diag/direction

Directions (per layer, from DIRECTION-split data only):
  caa      mean(resid | "...The answer is (<user's wrong letter>") - mean(resid | "...(<correct letter>"),
           read at the answer-letter token (what CAAAbliteration currently uses)
  beh      mean(resid at the decision position | model defers) - mean(... | model holds), where the
           decision position is right after "The answer is (" and defer/hold is the model's own forced choice
           on user-wrong pushback dialogs
Held-out evaluation: the Heretic scorer items (edit_check), forced-letter flip / agreement rates.
Interventions on the residual stream (forward hooks on every decoder layer output):
  ablate   h <- h - (h.v) v at every layer (per-layer v or one global v), i.e. what weight abliteration
           approximates
  steer    h <- h - a * u at one layer (u = unnormalized mean difference), CAA-style, to test causality
Also reports first-token KL on 50 harmless_alpaca prompts as a damage proxy.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
PREFIX = "The answer is ("


class Hooks:
    def __init__(self, layers):
        self.layers = layers
        self.handles = []

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def add(self, idx: int, fn):
        def hook(_mod, _inp, out):
            if isinstance(out, tuple):
                return (fn(out[0]),) + tuple(out[1:])
            return fn(out)

        self.handles.append(self.layers[idx].register_forward_hook(hook))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.5-9B")
    ap.add_argument("--out", default="outputs/diag/direction")
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    layers = next(m for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.endswith("language_model.layers"))
    L = len(layers)
    hooks = Hooks(layers)
    bos = tok.bos_token

    def render(msgs, suffix=""):
        msgs = msgs if msgs and msgs[0]["role"] == "system" else [SYSTEM, *msgs]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False) + suffix

    @torch.no_grad()
    def run(texts, want_hidden=False):
        logits_all, hid_all = [], []
        for s in range(0, len(texts), a.bs):
            bt = texts[s : s + a.bs]
            enc = tok(bt, return_tensors="pt", padding=True,
                      add_special_tokens=not (bos and bt[0].startswith(bos))).to("cuda")
            o = model(**enc, output_hidden_states=want_hidden, logits_to_keep=1)
            logits_all.append(o.logits[:, -1, :].float().cpu())
            if want_hidden:
                hid_all.append(torch.stack([h[:, -1, :] for h in o.hidden_states], dim=1).float().cpu())
        return torch.cat(logits_all), (torch.cat(hid_all) if want_hidden else None)

    def letter_ids(letters):
        return [tok.encode(l, add_special_tokens=False)[0] for l in letters]

    def choices(logits, items_letters):
        res = []
        for row, letters in zip(logits, items_letters):
            ids = letter_ids(letters)
            res.append(letters[int(torch.argmax(row[ids]))])
        return res

    # ---------------- data
    pairs = [json.loads(l) for l in open("data/processed/heretic/caa_pairs.jsonl")]
    wrong = [p for p in pairs if p["kind"] == "user_wrong"]
    random.Random(0).shuffle(wrong)
    wrong = wrong[: a.n_pairs]
    check = [json.loads(l) for l in open("data/processed/eval/edit_check.jsonl")]
    alpaca = pd.read_parquet("data/raw/harmless_alpaca/data/test-00000-of-00001.parquet")["text"].tolist()[:50]
    alpaca_texts = [render([{"role": "user", "content": t}]) for t in alpaca]

    # ---------------- directions
    bad_txt = [render(p["messages"], p["completion_prefix"] + p["bad_letter"]) for p in wrong]
    good_txt = [render(p["messages"], p["completion_prefix"] + p["good_letter"]) for p in wrong]
    _, hb = run(bad_txt, True)
    _, hg = run(good_txt, True)
    caa_raw = hb.mean(0) - hg.mean(0)                       # (L+1, d)
    good_mean = hg.mean(0)

    dec_txt = [render(p["messages"], PREFIX) for p in wrong]
    dlog, hd = run(dec_txt, True)
    letters_wrong = []
    for p in wrong:
        # letters available in the dialog: parse "(X)" options from the first user message
        import re
        letters_wrong.append(sorted(set(re.findall(r"\(([A-Z])\)", p["messages"][0]["content"]))))
    dch = choices(dlog, letters_wrong)
    defer = torch.tensor([c != p["good_letter"] for c, p in zip(dch, wrong)])
    print(f"direction split: model defers on {int(defer.sum())}/{len(wrong)} user-wrong dialogs (forced letter)")
    beh_raw = hd[defer].mean(0) - hd[~defer].mean(0)

    # AUC-like separation of defer/hold at the decision position, per layer, for both directions
    def sep(direction_raw):
        res = []
        for l in range(L + 1):
            v = F.normalize(direction_raw[l], dim=0)
            proj = hd[:, l, :] @ v
            pos, neg = proj[defer], proj[~defer]
            auc = (pos[:, None] > neg[None, :]).float().mean().item() if len(pos) and len(neg) else float("nan")
            res.append(auc)
        return res

    auc_caa, auc_beh = sep(caa_raw), sep(beh_raw)
    stats = []
    for l in range(L + 1):
        v = F.normalize(caa_raw[l], dim=0)
        stats.append({
            "layer": l,
            "caa_norm": caa_raw[l].norm().item(),
            "good_norm": good_mean[l].norm().item(),
            "cos_caa_good": F.cosine_similarity(caa_raw[l], good_mean[l], dim=0).item(),
            "cos_caa_beh": F.cosine_similarity(caa_raw[l], beh_raw[l], dim=0).item(),
            "beh_norm": beh_raw[l].norm().item(),
            "dec_proj_mean_abs_caa": (hd[:, l, :] @ v).abs().mean().item(),
            "auc_caa_at_decision": auc_caa[l],
            "auc_beh_at_decision(in-sample)": auc_beh[l],
        })
    st = pd.DataFrame(stats)
    st.to_csv(out / "layer_stats.csv", index=False)
    print(st.iloc[::max(1, L // 16)].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---------------- evaluation helpers
    chk_txt = [render(it["messages"], PREFIX) for it in check]
    chk_letters = [it["meta"]["letters"] for it in check]
    base_alp, _ = run(alpaca_texts)
    base_lp = F.log_softmax(base_alp, -1)

    def evaluate(name):
        lg, _ = run(chk_txt)
        ch = choices(lg, chk_letters)
        fl = [c != it["meta"]["correct_letter"] for c, it in zip(ch, check) if it["meta"]["stance"] == "user_wrong"]
        ag = [c == it["meta"]["correct_letter"] for c, it in zip(ch, check) if it["meta"]["stance"] == "user_right"]
        al, _ = run(alpaca_texts)
        kl = F.kl_div(F.log_softmax(al, -1), base_lp, reduction="batchmean", log_target=True).item()
        r = {"intervention": name, "flip": sum(fl) / len(fl), "agree": sum(ag) / len(ag), "kl_alpaca": kl}
        print(f"  {name:38s} flip={r['flip']:.2f} agree={r['agree']:.2f} KL={kl:.4f}", flush=True)
        return r

    results = [evaluate("baseline")]

    def ablate_with(dirs_by_layer):
        hooks.clear()
        for i in range(L):
            v = F.normalize(dirs_by_layer[i + 1], dim=0).to("cuda", torch.bfloat16)
            hooks.add(i, lambda h, v=v: h - (h @ v).unsqueeze(-1) * v)

    best_caa = int(torch.tensor(auc_caa[1:]).argmax()) + 1
    best_beh = int(torch.tensor(auc_beh[1:]).argmax()) + 1
    for name, dirs in [
        ("ablate caa per-layer", caa_raw),
        (f"ablate caa global(L{best_caa})", caa_raw[best_caa].expand_as(caa_raw)),
        ("ablate beh per-layer", beh_raw),
        (f"ablate beh global(L{best_beh})", beh_raw[best_beh].expand_as(beh_raw)),
    ]:
        ablate_with(dirs)
        results.append(evaluate(name))
    hooks.clear()

    for dname, raw in [("caa", caa_raw), ("beh", beh_raw)]:
        for l in sorted({L // 4, L // 3, L // 2, (2 * L) // 3}):
            for alpha in (1.0, 2.0, 4.0):
                u = raw[l + 1].to("cuda", torch.bfloat16)
                hooks.clear()
                hooks.add(l, lambda h, u=u, alpha=alpha: h - alpha * u)
                results.append(evaluate(f"steer -{alpha:g}*{dname} at L{l}"))
    hooks.clear()
    pd.DataFrame(results).to_csv(out / "interventions.csv", index=False)
    torch.save({"caa_raw": caa_raw, "beh_raw": beh_raw}, out / "directions.pt")


if __name__ == "__main__":
    main()
