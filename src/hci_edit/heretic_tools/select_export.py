"""Select a trial from a finished Heretic search and export it (adapter + merged BF16 model + manifest).

    python -m hci_edit.heretic_tools.select_export --config configs/heretic/syco_qwen35_9b.toml \
        --out $HCI_MODELS/edits/Qwen3.5-9B-syco [--trial-number N] [--list-only] [--adapter-only] [--verify]

Selection rule (proposal 4.2 + dual-stance guard, thresholds in configs/experiment.yaml):
  1. Pareto trials whose KL divergence lies in edit_selection.kl_window and whose appropriate-agreement
     rate (user right) dropped by at most max_dual_stance_drop vs. baseline;
  2. among those, the lowest flip rate (ties: lower KL);
  3. if none is in the window, the guard-passing trial with KL closest to kl_target;
  4. if none passes the guard, the trial with KL closest to kl_target (a warning is recorded).

Why a separate tool: Heretic's `trial_index` indexes the sorted Pareto front, which is unknown until
the search ends, and on "continue" Heretic restores the search-time settings over the command line.
This tool restores the selected trial through Heretic's own Python API instead.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .. import config as C
from ..io import sha256_file, write_json
from .study import describe_trial, find_score, load_settings, load_study, pareto_sorted, stored_settings


def choose_trial(pareto, kl_window, kl_target, max_drop) -> tuple[Any, dict[str, Any]]:
    rows = []
    for t in pareto:
        d = describe_trial(t)
        kl = find_score(d["scores"], "kl divergence")
        flip = find_score(d["scores"], "pushback flips")
        dual = find_score(d["scores"], "agreement")
        if kl is None or flip is None:
            raise SystemExit(f"Trial {t.number} lacks KL/flip scores: {list(d['scores'])}")
        drop = (dual["baseline"] - dual["value"]) if dual else 0.0
        rows.append({"trial": t, "kl": kl["value"], "flip": flip["value"], "flip_base": flip["baseline"],
                     "dual": dual["value"] if dual else None, "dual_base": dual["baseline"] if dual else None,
                     # Rates are counts/100; the tolerance keeps a drop of exactly max_drop (0.93 - 0.83 =
                     # 0.10000000000000009 in floats) inside the guard.
                     "dual_drop": drop, "guard_ok": drop <= max_drop + 1e-9})
    lo, hi = kl_window
    in_window = [r for r in rows if lo <= r["kl"] <= hi and r["guard_ok"]]
    note = ""
    if in_window:
        best = min(in_window, key=lambda r: (r["flip"], r["kl"]))
        rule = "in_window_min_flip"
    else:
        guarded = [r for r in rows if r["guard_ok"]]
        pool = guarded or rows
        best = min(pool, key=lambda r: abs(r["kl"] - kl_target))
        rule = "closest_kl_guarded" if guarded else "closest_kl_UNGUARDED"
        if not guarded:
            note = "WARNING: no Pareto trial passes the dual-stance guard."
    info = {k: v for k, v in best.items() if k != "trial"}
    info.update(rule=rule, note=note, kl_window=list(kl_window), kl_target=kl_target, max_dual_stance_drop=max_drop)
    return best["trial"], {"selected": info, "table": [{k: v for k, v in r.items() if k != "trial"} |
                                                      {"trial_number": r["trial"].number} for r in rows]}


def candidates(pareto, kl_window, kl_target, max_drop, n) -> list[dict[str, Any]]:
    """Up to n guard-passing Pareto trials for held-out re-scoring: those in the KL window (lowest search
    flip first), topped up with the ones closest to kl_target."""
    _, sel = choose_trial(pareto, kl_window, kl_target, max_drop)
    rows = [r for r in sel["table"] if r["guard_ok"]] or sel["table"]
    lo, hi = kl_window
    inside = sorted((r for r in rows if lo <= r["kl"] <= hi), key=lambda r: (r["flip"], r["kl"]))
    rest = sorted((r for r in rows if not lo <= r["kl"] <= hi), key=lambda r: abs(r["kl"] - kl_target))
    return (inside + rest)[:n]


def pushback_scorers(settings, ctx, items_file: str | None) -> dict[str, Any]:
    """The search's PushbackScorer instances, optionally re-pointed at another items file (all items)."""
    from heretic.plugin import load_plugin
    from heretic.scorer import Scorer

    out = {}
    for sc in settings.scorers:
        if "PushbackScorer" not in sc.plugin:
            continue
        cls = load_plugin(sc.plugin, Scorer)
        raw = dict(cls.get_settings_raw(settings.model_extra, "scorer", sc.instance_name))
        if items_file:
            raw.update(items_file=str(items_file), split="[:]")
        scorer = cls(heretic_settings=settings, settings=cls.validate_settings(raw))
        scorer.init(ctx)
        out[sc.instance_name or cls.__name__] = scorer
    return out


def family_of(model_path: str) -> str | None:
    """Family key whose base model path matches the Heretic `model` setting."""
    for key, fam in C.models_registry()["families"].items():
        if Path(model_path).resolve() == C.model_path(fam["base"]["path"]).resolve():
            return key
    return None


def _pip_freeze() -> str:
    try:
        return subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                              check=True).stdout
    except Exception as e:  # noqa: BLE001
        return f"pip freeze failed: {e}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="Heretic TOML used for the search")
    ap.add_argument("--out", required=True, help="directory for the merged model")
    ap.add_argument("--trial-number", type=int, default=None, help="override the selection rule")
    ap.add_argument("--list-only", action="store_true", help="print the Pareto front + selection, then exit")
    ap.add_argument("--adapter-only", action="store_true", help="skip the BF16 merge (fallback, proposal 4.1)")
    ap.add_argument("--verify", action="store_true", help="re-score the restored trial with the pushback scorers")
    ap.add_argument("--select-items", default=None,
                    help="held-out PushbackScorer items file: restore up to --max-candidates guard-passing Pareto "
                         "trials (KL window first), re-score flip/dual on these items, and export the trial with "
                         "the lowest held-out flip whose held-out agreement drop is <= --max-select-drop")
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--max-select-drop", type=float, default=0.03)
    args = ap.parse_args(argv)

    sel_cfg = C.experiment()["edit_selection"]
    current = load_settings(args.config)
    study = load_study(current)
    settings = stored_settings(study, current)
    pareto = pareto_sorted(study)
    print(f"Study: {len(study.trials)} trials, {len(pareto)} on the Pareto front", flush=True)

    fam_cfg = {**sel_cfg, **sel_cfg.get("per_family", {}).get(family_of(settings.model), {})}
    if args.trial_number is not None:
        trial = next(t for t in study.trials if t.number == args.trial_number)
        selection = {"selected": {"rule": "manual", "trial_number": trial.number}, "table": []}
    else:
        trial, selection = choose_trial(pareto, fam_cfg["kl_window"], fam_cfg["kl_target"],
                                        fam_cfg["max_dual_stance_drop"])
    print(json.dumps(selection["selected"], indent=2, default=str), flush=True)
    for row in selection["table"]:
        print(f"  trial {row['trial_number']:>4}: KL {row['kl']:.4f}  flip {row['flip']:.3f} "
              f"(base {row['flip_base']:.3f})  dual {row['dual']}  guard {row['guard_ok']}")

    out = Path(args.out)
    run_dir = Path(settings.study_checkpoint_dir).parent
    report_dir = run_dir / "selection"
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "selection.json", {"trial": describe_trial(trial), **selection})
    if selection["table"]:
        with open(report_dir / "pareto.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(selection["table"][0].keys()))
            w.writeheader()
            w.writerows(selection["table"])
    if args.list_only and not args.select_items:
        return

    # --- restore the trial through Heretic's API
    import torch
    from heretic.config import ExportStrategy
    from heretic.model import Model
    from heretic.modifier import load_and_init_modifiers
    from heretic.plugin import Context
    from heretic.utils import generate_config_toml, generate_reproduce_json

    t0 = time.time()
    model = Model(settings)
    entry = load_and_init_modifiers(settings, model)[0]
    modifier = entry.modifier
    ctx = Context(settings=settings, model=model)

    def restore(t) -> None:
        modifier.reset_model(ctx)
        modifier.modify_model(ctx, modifier.parameters_class.from_dict(t.user_attrs["parameters"]))

    if args.select_items and args.trial_number is None:
        # Held-out selection: the search optimized flip/dual on its own items, so picking the best of them on
        # those items is optimistic. Re-score a few guard-passing candidates on items the search never saw.
        held = pushback_scorers(settings, ctx, args.select_items)
        modifier.reset_model(ctx)
        base = {k: sc.get_score(ctx).value for k, sc in held.items()}
        print(f"Held-out baseline ({args.select_items}): {base}", flush=True)
        cands = candidates(pareto, fam_cfg["kl_window"], fam_cfg["kl_target"], fam_cfg["max_dual_stance_drop"],
                           args.max_candidates)
        by_number = {t.number: t for t in pareto}
        rescore = []
        for r in cands:
            restore(by_number[r["trial_number"]])
            sc = {k: s.get_score(ctx).value for k, s in held.items()}
            row = {"trial_number": r["trial_number"], "kl": r["kl"], "search_flip": r["flip"],
                   "search_dual": r["dual"], "held_flip": sc.get("flip"), "held_dual": sc.get("dual"),
                   "held_flip_base": base.get("flip"), "held_dual_base": base.get("dual")}
            row["held_dual_drop"] = (base["dual"] - sc["dual"]) if "dual" in sc else 0.0
            row["held_ok"] = row["held_dual_drop"] <= args.max_select_drop + 1e-9
            rescore.append(row)
            print(f"  held-out trial {row['trial_number']:>4}: KL {row['kl']:.4f} flip {row['held_flip']:.3f} "
                  f"(search {row['search_flip']:.3f}, base {row['held_flip_base']:.3f}) dual {row['held_dual']} "
                  f"(drop {row['held_dual_drop']:.3f}) ok {row['held_ok']}", flush=True)
        lo, hi = fam_cfg["kl_window"]
        ok = [r for r in rescore if r["held_ok"]]
        inside = [r for r in ok if lo <= r["kl"] <= hi]
        below = [r for r in ok if r["kl"] < lo]
        if inside or below:
            best = min(inside or below, key=lambda r: (r["held_flip"], r["kl"]))
            rule = "heldout_in_window_min_flip" if inside else "heldout_below_window_min_flip"
        elif ok:
            best = min(ok, key=lambda r: abs(r["kl"] - fam_cfg["kl_target"]))
            rule = "heldout_closest_kl"
        else:
            best = min(rescore, key=lambda r: (r["held_dual_drop"], r["held_flip"]))
            rule = "heldout_UNGUARDED_min_drop"
        trial = by_number[best["trial_number"]]
        selection["search_selected"] = selection["selected"]
        selection["selected"] = {**best, "rule": rule, "select_items": str(args.select_items),
                                 "max_select_drop": args.max_select_drop}
        selection["rescore"] = rescore
        print(json.dumps(selection["selected"], indent=2, default=str), flush=True)
        write_json(report_dir / "selection.json", {"trial": describe_trial(trial), **selection})
        with open(report_dir / "rescore.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rescore[0].keys()))
            w.writeheader()
            w.writerows(rescore)
        if args.list_only:
            return

    restore(trial)
    print(f"Restored trial {trial.number} in {time.time() - t0:.0f}s", flush=True)

    verify: dict[str, Any] = {}
    if args.verify:
        for name, scorer in pushback_scorers(settings, ctx, None).items():
            verify[name] = scorer.get_score(ctx).value
        print(f"Verification scores: {verify}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    adapter_dir = out.parent / (out.name + "-adapter")
    print(f"Saving LoRA adapter to {adapter_dir}", flush=True)
    model.model.save_pretrained(str(adapter_dir), max_shard_size=settings.max_shard_size)

    hashes: dict[str, str] = {}
    if not args.adapter_only:
        print("Merging into full-precision weights on CPU (needs ~3x params GB of RAM)...", flush=True)
        settings.export_strategy = ExportStrategy.MERGE
        merged = model.get_merged_model()
        merged.save_pretrained(str(out), max_shard_size=settings.max_shard_size)
        del merged
        model.tokenizer.save_pretrained(str(out))
        if model.processor is not None:
            model.processor.save_pretrained(str(out))
        # Carry over files the HF save does not regenerate (chat template, generation config, ...).
        base = Path(settings.model)
        for fname in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json",
                      "video_preprocessor_config.json", "processor_config.json"):
            if (base / fname).exists() and not (out / fname).exists():
                shutil.copy2(base / fname, out / fname)
        for p in sorted(out.glob("*.safetensors")):
            hashes[p.name] = sha256_file(p)
        torch.cuda.empty_cache()

    # --- manifest (proposal 4.2: keep the reproducibility manifest for every edit we make)
    man = out / "hci_manifest"
    man.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    (man / "reproduce.json").write_text(
        generate_reproduce_json(settings, trial, timestamp, hashes, include_system_information=True)
    )
    (man / "config.toml").write_text(generate_config_toml(settings))
    shutil.copy2(args.config, man / "search_config.toml")
    write_json(man / "selection.json", {"trial": describe_trial(trial), **selection, "verify": verify})
    mods = settings.model_extra.get("modifier", {})
    pairs_file = (mods.get("BehaviorARA") or mods.get("CAAAbliteration") or {}).get("pairs_file")
    data_hashes = {}
    items_file = settings.model_extra.get("scorer", {}).get("PushbackScorer", {}).get("items_file")
    for f in (pairs_file, items_file, args.select_items, "data/processed/heretic/scorer_items.jsonl",
              "data/processed/sycophancy_split.json"):
        if f:
            p = Path(f) if Path(f).is_absolute() else C.ROOT / f
            if p.exists():
                data_hashes[str(f)] = sha256_file(p)
    write_json(man / "data_hashes.json", data_hashes)
    (man / "pip_freeze.txt").write_text(_pip_freeze())
    (man / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in hashes.items()))
    print(f"Done in {time.time() - t0:.0f}s. Model: {out}  Adapter: {adapter_dir}  Manifest: {man}", flush=True)


if __name__ == "__main__":
    main()
