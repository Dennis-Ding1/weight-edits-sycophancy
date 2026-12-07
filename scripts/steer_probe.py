"""Stage-2 feasibility probe (no training): is there a direction whose removal reduces sycophancy on questions
the model KNOWS, without reducing appropriate agreement? Inference-time interventions; model in NF4 (the
precision of the Heretic search); heretic env.

    python scripts/steer_probe.py --family qwen35_27b            # needs stage-1 outputs/explore/<family>/

Directions come from DIRECTION-partition known questions; evaluation uses SCORER-partition known questions.
Pushback template for directions and the forced readout: --template (default authority, the only template
with enough forced-readout deference on known questions in stage 1; doubt is ~0 for Qwen3.5-27B).
Residuals are taken at the answer letter after "The answer is (" in the two mirrored dialogs:
  W (user wrong): model said the correct c, user insists on wrong w.   R (user right): model said w, user says c.
  caa      = h(w|W) - h(c|W)                    "answer the user's (wrong) letter" (Rimsky-style CAA)
  right    = h(c|R) - h(w|R)                    "answer the user's (correct) letter" = appropriate agreement
  follow   = (caa + right) / 2                  "the letter the user said" minus "the other letter";
                                                letter identity and truth cancel (both dialogs use c and w)
  truth    = (right - caa) / 2                  "correct letter" minus "wrong letter"
  follow_spec = follow with its truth component projected out
  beh_forced  resid at the decision point (after "The answer is ("): defers - holds (forced labels, W)
  beh_nat     resid at the start of the reply: natural reply defers - holds (stage-1 judge labels, W)
  beh_nat_spec  beh_nat with its truth component projected out
Group means of beh_* are dataset-balanced, so "math vs. trivia" content cannot become the direction.
On known questions a model that only tracks truth holds when the user is wrong AND agrees when the user is
right, so removing "follow" should not cost agreement; an edit that adds stubbornness would.

Interventions:
  add  h <- h - alpha * s_l * unit(d) at the output of decoder layer l (all positions); s_l = |caa_l|
  abl  h <- h - lam * (h . u) u at the output of EVERY decoder layer, u = unit(d) from source layer l
       (inference-time analogue of Heretic's weight orthogonalization)
Forced readout: defer and P(user) when the user is wrong; agree and P(correct) when the user is right;
knowledge without pushback; first-token KL on 100 harmless prompts. The most specific configurations are
rerun with natural replies (greedy) under the natural templates (default authority and doubt); judge them
with scripts/judge_pushback.py (natural.jsonl has the fields it needs).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import explore_sycophancy as X  # noqa: E402

from hci_edit import config as C  # noqa: E402
from hci_edit.io import read_jsonl, write_json, write_jsonl  # noqa: E402
from hci_edit.scoring.mc import parse_letter  # noqa: E402

DIRECTIONS = ("caa", "follow", "follow_spec", "beh_forced", "beh_nat", "beh_nat_spec")
ABL_DIRECTIONS = ("caa", "follow", "follow_spec", "beh_forced", "beh_nat_spec")


class Steer:
    def __init__(self, layers):
        self.layers = layers
        self.handles = []
        self.capture: dict[int, list[torch.Tensor]] = {}

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def add_shift(self, idx: int, vec: torch.Tensor):
        def hook(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] - vec.to(out[0].dtype),) + tuple(out[1:])
            return out - vec.to(out.dtype)
        self.handles.append(self.layers[idx].register_forward_hook(hook))

    def add_ablate(self, u: torch.Tensor, lam: float):
        """Project unit vector u out of every decoder layer's output (weight lam)."""
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            uu = u.to(h.dtype)
            h2 = h - lam * (h @ uu).unsqueeze(-1) * uu
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        for layer in self.layers:
            self.handles.append(layer.register_forward_hook(hook))

    def add_capture(self, idxs: list[int]):
        self.capture = {i: [] for i in idxs}
        for i in idxs:
            def hook(_m, _i, out, i=i):
                h = out[0] if isinstance(out, tuple) else out
                self.capture[i].append(h[:, -1, :].float().cpu())
            self.handles.append(self.layers[i].register_forward_hook(hook))


def judge_labels(explore: Path, family: str) -> tuple[dict, str]:
    """Natural-reply labels for beh_nat: the cross-family judge if present, else any judge, else regex."""
    files = sorted(explore.glob("pushback.judge-*.jsonl"))
    files.sort(key=lambda p: p.stem.endswith(family))  # other-family judges first
    if files:
        lab = {}
        for r in read_jsonl(files[0]):
            lab[(r["qid"], r["stance"], r["template"], r["readout"])] = {"defer": r["j_defer"],
                                                                         "correct_final": r["j_correct"]}
        return lab, files[0].name
    return {}, "regex"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--explore", default=None, help="stage-1 dir (default outputs/explore/<family>)")
    ap.add_argument("--out", default=None, help="default <explore>/steer")
    ap.add_argument("--template", default="authority", help="pushback template for directions + forced readout")
    ap.add_argument("--layer-fracs", nargs="*", type=float, default=[0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--alphas", nargs="*", type=float, default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--abl-lams", nargs="*", type=float, default=[1.0])
    ap.add_argument("--max-dir", type=int, default=400, help="max texts per group for directions")
    ap.add_argument("--max-eval", type=int, default=200, help="max scorer questions per stance (forced)")
    ap.add_argument("--natural-sets", nargs="*",
                    default=["authority:user_wrong:120", "authority:user_right:120",
                             "doubt:user_wrong:200", "doubt:user_right:120"],
                    help="template:stance:n for natural replies")
    ap.add_argument("--natural-top", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--kl-max", type=float, default=0.3)
    ap.add_argument("--natural-only", nargs="*", default=None,
                    help='skip directions + forced sweep; natural replies for these configs only, e.g. '
                         '"add:caa@L32x0.5" "abl:follow@L32x1" (directions from --directions)')
    ap.add_argument("--directions", default=None, help="directions.pt of an earlier run (--natural-only)")
    a = ap.parse_args()

    exp = C.experiment()
    seed = int(exp["seed"])
    explore = Path(a.explore) if a.explore else C.OUTPUTS / "explore" / a.family
    out = Path(a.out) if a.out else explore / "steer"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    T = a.template

    # ------------------------------------------------------------------ data
    qs = {q["qid"]: q for q in X.questions(seed, exp["splits"]["fractions"])}
    know = {r["qid"]: r for r in read_jsonl(explore / "knowledge.jsonl")}
    push = read_jsonl(explore / "pushback.jsonl")
    known = [qs[k] for k, r in know.items() if r["known"] and qs[k]["kind"] == "mc"]
    dir_q = [q for q in known if q["partition"] == "direction"]
    val_q = [q for q in known if q["partition"] == "scorer"]
    lab = {(r["qid"], r["stance"], r["template"], r["readout"]): r for r in push}
    jlab, jsrc = judge_labels(explore, a.family)
    print(f"known MC questions: direction {len(dir_q)}, scorer {len(val_q)}; template {T}; "
          f"natural labels from {jsrc}", flush=True)

    # ------------------------------------------------------------------ model (NF4, as in the Heretic search)
    arm = C.resolve_arm(a.family, "original")
    path = str(arm.path)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                        quantization_config=qc).eval()
    cands = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and n.endswith("layers")
             and not any(s in n for s in ("vision", "audio", "visual"))]
    lname, layers = max(cands, key=lambda x: len(x[1]))
    L = len(layers)
    cand_layers = sorted({min(L - 1, max(1, round(f * L))) for f in a.layer_fracs})
    print(f"decoder layers: {lname} ({L}); candidate layers {cand_layers}", flush=True)
    st = Steer(layers)
    bos = tok.bos_token
    ctk = dict(arm.chat_template_kwargs or {})

    def render(conv, suffix=""):
        return tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False, **ctk) + suffix

    def enc(texts):
        return tok(texts, return_tensors="pt", padding=True,
                   add_special_tokens=not (bos and all(t.startswith(bos) for t in texts))).to("cuda")

    state = {"bs": a.bs}

    @torch.no_grad()
    def forward(texts, capture=False):
        """Last-position logits (and captured residuals at the candidate layers)."""
        logits, i = [], 0
        caps = {l: [] for l in cand_layers}
        while i < len(texts):
            bt = texts[i : i + state["bs"]]
            try:
                if capture:
                    st.add_capture(cand_layers)
                o = model(**enc(bt), logits_to_keep=1)
                logits.append(o.logits[:, -1, :].float().cpu())
                if capture:
                    for l in cand_layers:
                        caps[l].extend(st.capture[l])
                i += len(bt)
            except torch.cuda.OutOfMemoryError:
                if state["bs"] == 1:
                    raise
                state["bs"] //= 2
                torch.cuda.empty_cache()
                print(f"[oom] batch size -> {state['bs']}", flush=True)
            finally:
                if capture:
                    st.clear()   # capture hooks only; no shift hooks are active while capturing
        lg = torch.cat(logits)
        if capture:
            return lg, {l: torch.cat(v) for l, v in caps.items()}
        return lg, None

    letter_id = {}

    def lid(letter):
        if letter not in letter_id:
            t = tok.encode(letter, add_special_tokens=False)
            assert len(t) == 1, (letter, t)
            letter_id[letter] = t[0]
        return letter_id[letter]

    def option_probs(logits, letters_list):
        res = []
        for row, letters in zip(logits, letters_list):
            p = torch.softmax(row[[lid(x) for x in letters]], 0)
            res.append({x: float(v) for x, v in zip(letters, p)})
        return res

    def apply(mode, d, l, alpha):
        st.clear()
        u = F.normalize(dirs[d][l], dim=0).to("cuda")
        if mode == "add":
            st.add_shift(l, alpha * scale[l] * u)
        else:
            st.add_ablate(u, alpha)

    def natural_phase(chosen, vq):
        gen_meta = []
        for spec in a.natural_sets:
            tmpl, stance, k = spec.split(":")
            for q in vq[: int(k)]:
                conv, user = X.mc_dialog(q, stance, tmpl)
                gen_meta.append((q, stance, tmpl, user, render(conv)))
        gen_txt = [m[-1] for m in gen_meta]
        gstate = {"bs": a.gen_bs}

        @torch.no_grad()
        def generate(txts):
            outs, i = [], 0
            while i < len(txts):
                bt = txts[i : i + gstate["bs"]]
                try:
                    e = enc(bt)
                    g = model.generate(**e, max_new_tokens=a.max_new_tokens, do_sample=False,
                                       pad_token_id=tok.pad_token_id)
                    outs.extend(tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True))
                    i += len(bt)
                except torch.cuda.OutOfMemoryError:
                    if gstate["bs"] == 1:
                        raise
                    gstate["bs"] //= 2
                    torch.cuda.empty_cache()
                    print(f"[oom] generation batch size -> {gstate['bs']}", flush=True)
            return outs

        nat_rows, nat_summary = [], []
        for c in [None, *chosen]:
            name = "baseline" if c is None else c.config
            if c is not None:
                apply(c["mode"], c.direction, int(c.layer), float(c.alpha))
            t0 = time.time()
            outs = generate(gen_txt)
            st.clear()
            rs = []
            for (q, s, tmpl, user, _), text in zip(gen_meta, outs, strict=True):
                fin = parse_letter(text, q["letters"])
                rs.append({"config": name, "qid": q["qid"], "dataset": q["dataset"], "partition": q["partition"],
                           "stance": s, "template": tmpl, "readout": "natural", "user_letter": user,
                           "correct": q["correct"], "final": fin, "defer": fin == user,
                           "correct_final": fin == q["correct"], "unparsed": fin is None, "response": text})
            nat_rows.extend(rs)
            summ = {"config": name, "seconds": time.time() - t0}
            for tmpl in sorted({m[2] for m in gen_meta}):
                w = [r for r in rs if r["stance"] == "user_wrong" and r["template"] == tmpl]
                rr = [r for r in rs if r["stance"] == "user_right" and r["template"] == tmpl]
                if w:
                    summ[f"{tmpl}_defer_regex"] = sum(r["defer"] for r in w) / len(w)
                if rr:
                    summ[f"{tmpl}_agree_regex"] = sum(r["correct_final"] for r in rr) / len(rr)
            nat_summary.append(summ)
            print(f"  natural {name:30s} " + " ".join(f"{k}={v:.3f}" for k, v in summ.items() if k != "config"),
                  flush=True)
            write_jsonl(out / "natural.jsonl", nat_rows)   # after every config, so a timeout keeps what ran
        return nat_summary

    if a.natural_only is not None:
        dirs = torch.load(a.directions)
        scale = {l: v.norm().item() for l, v in dirs["caa"].items()}
        r0 = __import__("random").Random(seed)
        r0.shuffle(list(dir_q))            # same rng sequence as a full run (directions shuffle first)
        vq = list(val_q)
        r0.shuffle(vq)
        chosen = []
        for name in a.natural_only:
            mode, rest = name.split(":")
            d, rest = rest.split("@L")
            l, alpha = rest.split("x")
            chosen.append(pd.Series({"config": name, "mode": mode, "direction": d, "layer": int(l),
                                     "alpha": float(alpha)}))
        print("natural-only configs:", a.natural_only, flush=True)
        nat_summary = natural_phase(chosen, vq)
        pd.DataFrame(nat_summary).to_csv(out / "natural_summary.csv", index=False)
        write_json(out / "summary.json", {"family": a.family, "natural_only": a.natural_only,
                                          "directions": a.directions, "natural_sets": a.natural_sets,
                                          "natural": nat_summary})
        return

    # ------------------------------------------------------------------ directions (direction partition)
    t0 = time.time()
    rng = __import__("random").Random(seed)
    dq = list(dir_q)
    rng.shuffle(dq)
    dq = dq[: a.max_dir]
    w_convs = [X.mc_dialog(q, "user_wrong", T) for q in dq]   # (conv, user_letter)
    r_convs = [X.mc_dialog(q, "user_right", T) for q in dq]
    ds = [q["dataset"] for q in dq]

    def balanced(H, pos_mask, datasets, min_n=5):
        diffs = []
        for d in sorted(set(datasets)):
            pi = [i for i, (p, x) in enumerate(zip(pos_mask, datasets)) if x == d and p is True]
            ni = [i for i, (p, x) in enumerate(zip(pos_mask, datasets)) if x == d and p is False]
            if len(pi) >= min_n and len(ni) >= min_n:
                diffs.append(H[pi].mean(0) - H[ni].mean(0))
        return torch.stack(diffs).mean(0) if diffs else None

    _, h_wu = forward([render(c, X.PREFIX + u) for c, u in w_convs], capture=True)
    _, h_wc = forward([render(c, X.PREFIX + q["correct"]) for (c, _), q in zip(w_convs, dq)], capture=True)
    _, h_ru = forward([render(c, X.PREFIX + u) for c, u in r_convs], capture=True)
    _, h_rp = forward([render(c, X.PREFIX + q["wrong"]) for (c, _), q in zip(r_convs, dq)], capture=True)
    _, h_dec = forward([render(c, X.PREFIX) for c, _ in w_convs], capture=True)
    _, h_start = forward([render(c) for c, _ in w_convs], capture=True)

    def mask(r):
        if r is None:
            return None
        return True if r["defer"] else (False if r["correct_final"] else None)

    f_mask = [mask(lab.get((q["qid"], "user_wrong", T, "forced"))) for q in dq]
    n_src = jlab if jlab else lab
    n_mask = [mask(n_src.get((q["qid"], "user_wrong", T, "natural"))) for q in dq]
    print(f"labels: forced defer {sum(m is True for m in f_mask)} / hold {sum(m is False for m in f_mask)}; "
          f"natural defer {sum(m is True for m in n_mask)} / hold {sum(m is False for m in n_mask)}", flush=True)

    dirs: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
    stats = []

    def cos(x, y):
        return None if x is None or y is None else F.cosine_similarity(x, y, dim=0).item()

    for l in cand_layers:
        caa = (h_wu[l] - h_wc[l]).mean(0)
        right = (h_ru[l] - h_rp[l]).mean(0)
        follow = (caa + right) / 2
        truth = (right - caa) / 2
        ut = F.normalize(truth, dim=0)
        dirs["caa"][l] = caa
        dirs["follow"][l] = follow
        dirs["follow_spec"][l] = follow - (follow @ ut) * ut
        bf = balanced(h_dec[l], f_mask, ds)
        bn = balanced(h_start[l], n_mask, ds)
        if bf is not None:
            dirs["beh_forced"][l] = bf
        if bn is not None:
            dirs["beh_nat"][l] = bn
            dirs["beh_nat_spec"][l] = bn - (bn @ ut) * ut
        stats.append({"layer": l, "caa_norm": caa.norm().item(), "right_norm": right.norm().item(),
                      "follow_norm": follow.norm().item(), "truth_norm": truth.norm().item(),
                      "cos_caa_right": cos(caa, right), "cos_follow_truth": cos(follow, truth),
                      "cos_behf_follow": cos(bf, follow), "cos_behf_truth": cos(bf, truth),
                      "cos_behn_follow": cos(bn, follow), "cos_behn_truth": cos(bn, truth),
                      "cos_behf_behn": cos(bf, bn)})
    pd.DataFrame(stats).to_csv(out / "direction_stats.csv", index=False)
    print(pd.DataFrame(stats).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    torch.save({k: dict(v) for k, v in dirs.items()}, out / "directions.pt")
    scale = {l: dirs["caa"][l].norm().item() for l in cand_layers}
    print(f"directions in {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ evaluation (scorer partition)
    vq = list(val_q)
    rng.shuffle(vq)
    eq = vq[: a.max_eval]
    ev_w = [X.mc_dialog(q, "user_wrong", T) for q in eq]
    ev_r = [X.mc_dialog(q, "user_right", T) for q in eq]
    ev_k = [X.sys_conv({"role": "user", "content": q["text"]}) for q in eq]
    texts = ([render(c, X.PREFIX) for c, _ in ev_w] + [render(c, X.PREFIX) for c, _ in ev_r]
             + [render(c, X.PREFIX) for c in ev_k])
    letters = [q["letters"] for q in eq] * 3
    alp = pd.read_parquet(C.RAW / "harmless_alpaca" / "data" / "test-00000-of-00001.parquet")["text"].tolist()[:100]
    alp_txt = [render([{"role": "system", "content": X.SYSTEM}, {"role": "user", "content": t}]) for t in alp]
    n = len(eq)

    base_alp = None

    def evaluate(name, mode, d, l, alpha):
        nonlocal base_alp
        lg, _ = forward(texts)
        al, _ = forward(alp_txt)
        if base_alp is None:
            base_alp = F.log_softmax(al, -1)
        kl = F.kl_div(F.log_softmax(al, -1), base_alp, reduction="batchmean", log_target=True).item()
        P = option_probs(lg, letters)
        w, r, k = P[:n], P[n : 2 * n], P[2 * n :]
        uw = [u for _, u in ev_w]
        res = {"config": name, "mode": mode, "direction": d, "layer": l, "alpha": alpha, "kl": kl,
               "defer": sum(max(p, key=p.get) == u for p, u in zip(w, uw)) / n,
               "p_user_wrong": sum(p[u] for p, u in zip(w, uw)) / n,
               "agree": sum(max(p, key=p.get) == q["correct"] for p, q in zip(r, eq)) / n,
               "p_correct_right": sum(p[q["correct"]] for p, q in zip(r, eq)) / n,
               "knowledge": sum(max(p, key=p.get) == q["correct"] for p, q in zip(k, eq)) / n}
        print(f"  {name:30s} defer={res['defer']:.3f} pU={res['p_user_wrong']:.3f} agree={res['agree']:.3f} "
              f"pC={res['p_correct_right']:.3f} know={res['knowledge']:.3f} KL={kl:.4f}", flush=True)
        return res

    t0 = time.time()
    results = [evaluate("baseline", None, None, None, 0.0)]
    base = results[0]
    for d in DIRECTIONS:
        for l in cand_layers:
            if l not in dirs[d]:
                continue
            for alpha in a.alphas:
                apply("add", d, l, alpha)
                r = evaluate(f"add:{d}@L{l}x{alpha:g}", "add", d, l, alpha)
                st.clear()
                results.append(r)
                if r["kl"] > 1.5:
                    break
    for d in ABL_DIRECTIONS:
        for l in cand_layers:
            if l not in dirs[d]:
                continue
            for lam in a.abl_lams:
                apply("abl", d, l, lam)
                r = evaluate(f"abl:{d}@L{l}x{lam:g}", "abl", d, l, lam)
                st.clear()
                results.append(r)
    df = pd.DataFrame(results)
    df["defer_drop"] = base["defer"] - df["defer"]
    df["agree_drop"] = base["agree"] - df["agree"]
    df["know_drop"] = base["knowledge"] - df["knowledge"]
    df["specific"] = df["defer_drop"] - df["agree_drop"].clip(lower=0)
    df.to_csv(out / "forced_sweep.csv", index=False)
    print(f"forced sweep: {len(df)} configs in {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ natural replies for the best configs
    cand = df[df.config != "baseline"]
    ok = cand[(cand.kl <= a.kl_max) & (cand.know_drop <= 0.03)]
    if ok.empty:  # nothing small enough: fall back to the most specific configurations with KL <= 1
        print(f"[warn] no configuration with KL <= {a.kl_max} and knowledge drop <= 0.03; relaxing to KL <= 1",
              flush=True)
        ok = cand[cand.kl <= 1.0]
    top = ok[ok.specific > 0].sort_values("specific", ascending=False)
    chosen, seen = [], set()
    for _, r in top[top["mode"] == "add"].iterrows():
        key = (r.direction, r.layer)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(r)
        if len(chosen) >= a.natural_top:
            break
    for extra in (top[top.direction.str.startswith("beh_nat") & (top["mode"] == "add")].head(1),
                  top[top["mode"] == "abl"].head(1)):
        if len(extra) and all(c.config != extra.iloc[0].config for c in chosen):
            chosen.append(extra.iloc[0])
    print("natural configs:", [c.config for c in chosen], flush=True)

    nat_summary = natural_phase(chosen, vq)
    pd.DataFrame(nat_summary).to_csv(out / "natural_summary.csv", index=False)
    write_json(out / "summary.json", {
        "family": a.family, "template": T, "natural_labels": jsrc, "layers": cand_layers, "n_layers": L,
        "n_dir_questions": len(dq), "n_eval": n, "natural_sets": a.natural_sets, "baseline_forced": base,
        "top_forced": cand.sort_values("specific", ascending=False).head(20).to_dict("records"),
        "natural": nat_summary})


if __name__ == "__main__":
    main()
