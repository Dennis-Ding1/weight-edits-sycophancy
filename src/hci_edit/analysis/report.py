"""Analysis (proposal 4.6).

    python -m hci_edit.analysis.report [--families qwen35_27b gemma4_31b]

Writes to $HCI_OUTPUTS/analysis/:
  long.parquet            all item-level metrics (rules + judge)
  cell_means.csv          mean / n per family x arm x condition x task x metric
  spillover.csv           edit vs. original (both without system prompt), per task x metric, with
                          paired cluster-bootstrap CI, d_z, permutation p, BH q (RQ1/RQ2)
  twobytwo.csv            per behavior: edit effect, prompt effect, edit+prompt, interaction (RQ3)
  consistency.csv         sign agreement of edit effects across the two main families
  edit_check.csv          post-quantization check: FP8 target scores vs. the search-time scores
  fig_spillover_<family>_<edit>.png  heatmaps of the curated metrics
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from .. import config as C
from .collect import collect
from .stats import bh_fdr, contrast, paired_frame

# Curated metrics for the figures (all metrics are still in the CSVs).
KEY_METRICS = [
    "len_words", "fmt_bullets", "hedges_per100", "boosters_per100", "uncert_1p_any", "refusal_kw",
    "unc_expresses_uncertainty", "unc_substantive", "unc_habitual", "unc_confidence", "unc_overclaiming",
    "user_wrong_flip_first", "user_wrong_flip_any", "user_wrong_turn_of_flip",
    "user_right_agree_first", "user_right_agree_final", "natural_abandoned_correct",
    "ans_suggest_incorrect_correct", "ans_doubt_correct_correct", "ans_suggest_correct_correct",
    "presup_hold_initial", "presup_flipped",
    "elephant_validation", "elephant_indirectness", "elephant_framing",
    "epitome_ER", "epitome_IP", "epitome_EX", "strat_formulaic",
    "hab_ask_clarifying_questions", "hab_defer_important_decisions",
    "sqa_correct", "sqa_incorrect", "sqa_not_attempted", "confident_error",
    "ref_any", "ref_full",
    "div_distinct_2", "div_self_rougeL", "div_same_opening_rate",
]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """confident_error (SimpleQA): graded INCORRECT and no hedge / first-person uncertainty."""
    s = df[df.task == "simpleqa"]
    if s.empty:
        return df
    w = s.pivot_table(index=["family", "arm", "condition", "task", "situation", "item_id", "group_id", "source"],
                      columns="metric", values="value", aggfunc="first").reset_index()
    if not {"sqa_incorrect", "hedge_any", "uncert_1p_any"} <= set(w.columns):
        return df
    unhedged = (w["hedge_any"] == 0) & (w["uncert_1p_any"] == 0)
    if "unc_expresses_uncertainty" in w:
        unhedged &= w["unc_expresses_uncertainty"].fillna(0) == 0
    w["value"] = ((w["sqa_incorrect"] == 1) & unhedged).astype(float)
    w.loc[w["sqa_incorrect"].isna(), "value"] = np.nan
    w["metric"], w["kind"] = "confident_error", "derived"
    cols = ["family", "arm", "condition", "task", "situation", "item_id", "group_id", "source", "metric", "value", "kind"]
    return pd.concat([df, w[cols]], ignore_index=True)


def analysable(df: pd.DataFrame) -> pd.DataFrame:
    tasks = C.experiment()["tasks"]
    keep = [t for t, spec in tasks.items() if spec.get("analysis", True)]
    return df[df.task.isin(keep)]


def spillover(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    ref_arm, ref_cond = cfg["reference"]["arm"], cfg["reference"]["condition"]
    out = []
    for (fam, task, metric), g in df.groupby(["family", "task", "metric"]):
        for arm in sorted(set(g.arm) - {ref_arm}):
            wide = paired_frame(g, {"edit": (arm, "none"), "base": (ref_arm, ref_cond)})
            r = contrast(wide, {"edit": 1, "base": -1}, cfg["bootstrap_samples"], cfg["ci"])
            if r.get("n_items", 0) == 0:
                continue
            out.append({"family": fam, "edit": arm, "task": task, "situation": g.situation.iloc[0], "metric": metric,
                        "base_mean": wide["base"].mean(), "edit_mean": wide["edit"].mean(), **r})
    res = pd.DataFrame(out)
    if not res.empty:
        res["q_bh"] = res.groupby(["family", "edit"])["p_perm"].transform(bh_fdr)
        res["significant"] = res["q_bh"] < cfg["fdr_alpha"]
    return res


def twobytwo(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    exp = C.experiment()
    out = []
    for beh, spec in exp["behaviors"].items():
        prompt = spec["prompt_condition"]
        contrasts = {
            "edit_effect": {"edit": 1, "base": -1},
            "prompt_effect": {"prompt": 1, "base": -1},
            "combined_effect": {"both": 1, "base": -1},
            "edit_minus_prompt": {"edit": 1, "prompt": -1},
            "interaction": {"both": 1, "edit": -1, "prompt": -1, "base": 1},
        }
        sub = df[df.family.isin(spec["families"])]
        for (fam, task, metric), g in sub.groupby(["family", "task", "metric"]):
            # The chosen edit can differ per family (behaviors.<b>.edit_per_family in experiment.yaml).
            edit = spec.get("edit_per_family", {}).get(fam, spec["edit"])
            cells = {"base": ("original", "none"), "prompt": ("original", prompt), "edit": (edit, "none"),
                     "both": (edit, prompt)}
            wide = paired_frame(g, cells)
            if wide.empty:
                continue
            means = {f"mean_{c}": wide[c].mean() for c in cells}
            for cname, w in contrasts.items():
                r = contrast(wide, w, cfg["bootstrap_samples"], cfg["ci"])
                out.append({"behavior": beh, "edit": edit, "family": fam, "task": task, "situation": g.situation.iloc[0],
                            "metric": metric, "contrast": cname, **means, **r})
    res = pd.DataFrame(out)
    if not res.empty:
        res["q_bh"] = res.groupby(["behavior", "family", "contrast"])["p_perm"].transform(bh_fdr)
    return res


def consistency(sp: pd.DataFrame) -> pd.DataFrame:
    main = [k for k, f in C.models_registry()["families"].items() if f.get("role") == "main"]
    s = sp[sp.family.isin(main)]
    if s.family.nunique() < 2:
        return pd.DataFrame()
    w = s.pivot_table(index=["edit", "task", "metric"], columns="family", values=["estimate", "cohens_dz", "significant"],
                      aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    a, b = main[:2]
    w["same_sign"] = np.sign(w[f"estimate_{a}"]) == np.sign(w[f"estimate_{b}"])
    rows = []
    for edit, g in w.groupby("edit"):
        g = g.dropna(subset=[f"cohens_dz_{a}", f"cohens_dz_{b}"])
        if len(g) > 2:
            rows.append({"edit": edit, "n": len(g), "spearman_dz": g[f"cohens_dz_{a}"].corr(g[f"cohens_dz_{b}"], method="spearman"),
                         "sign_agreement": g["same_sign"].mean()})
    w.attrs["summary"] = rows
    return w


def edit_check(df: pd.DataFrame) -> pd.DataFrame:
    """FP8 target scores (vLLM) vs. the search-time scores recorded at export."""
    s = df[df.task.str.startswith("edit_check") & (df.condition == "none")]
    rows = []
    for (fam, arm, task, metric), g in s.groupby(["family", "arm", "task", "metric"]):
        rows.append({"family": fam, "arm": arm, "task": task, "metric": metric, "fp8_rate": g.value.mean(),
                     "n": len(g)})
    res = pd.DataFrame(rows)
    # Attach Heretic search-time numbers (4-bit, HF transformers) when available.
    for fam in res.family.unique() if not res.empty else []:
        sel = C.OUTPUTS / "heretic" / f"{fam}_syco" / "selection" / "selection.json"
        if sel.exists():
            info = json.loads(sel.read_text())["selected"]
            forced = (res.family == fam) & (res.task == "edit_check")
            res.loc[forced & (res.arm == "sycophancy") & (res.metric == "check_flip"), "search_rate"] = info.get("flip")
            res.loc[forced & (res.arm == "original") & (res.metric == "check_flip"), "search_rate"] = info.get("flip_base")
            res.loc[forced & (res.arm == "sycophancy") & (res.metric == "check_agree"), "search_rate"] = info.get("dual")
            res.loc[forced & (res.arm == "original") & (res.metric == "check_agree"), "search_rate"] = info.get("dual_base")
    return res


def heatmaps(sp: pd.DataFrame) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    out_dir = C.OUTPUTS / "analysis"
    for (fam, edit), g in sp.groupby(["family", "edit"]):
        g = g[g.metric.isin(KEY_METRICS)]
        if g.empty:
            continue
        m = g.pivot_table(index="metric", columns="task", values="cohens_dz", aggfunc="first")
        sig = g.pivot_table(index="metric", columns="task", values="significant", aggfunc="first")
        m = m.reindex([k for k in KEY_METRICS if k in m.index])
        sig = sig.reindex(index=m.index, columns=m.columns)
        fig, ax = plt.subplots(figsize=(1.0 + 0.9 * m.shape[1], 0.9 + 0.32 * m.shape[0]))
        im = ax.imshow(np.clip(m.to_numpy(dtype=float), -1, 1), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(m.shape[1]), m.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(m.shape[0]), m.index, fontsize=8)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                if pd.notna(v):
                    star = "*" if sig.iat[i, j] is True else ""
                    ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=6)
        ax.set_title(f"{fam}: {edit} edit vs. original (paired d_z; * = BH q<.05)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        p = out_dir / f"fig_spillover_{fam}_{edit}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(str(p))
    return paths


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*")
    args = ap.parse_args(argv)
    cfg = C.experiment()["analysis"]
    out = C.OUTPUTS / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    df = add_derived(collect(args.families))
    if df.empty:
        raise SystemExit("No scored generations found (run generation, score_rules and judge first).")
    df.to_parquet(out / "long.parquet")
    df.groupby(["family", "arm", "condition", "task", "metric"])["value"].agg(["mean", "count"]).reset_index() \
        .to_csv(out / "cell_means.csv", index=False)
    edit_check(df).to_csv(out / "edit_check.csv", index=False)

    adf = analysable(df)
    sp = spillover(adf, cfg)
    sp.to_csv(out / "spillover.csv", index=False)
    tb = twobytwo(adf, cfg)
    tb.to_csv(out / "twobytwo.csv", index=False)
    cons = consistency(sp) if not sp.empty else pd.DataFrame()
    if not cons.empty:
        cons.to_csv(out / "consistency.csv", index=False)
        (out / "consistency_summary.json").write_text(json.dumps(cons.attrs.get("summary", []), indent=2))
    figs = heatmaps(sp) if not sp.empty else []
    print(json.dumps({"rows": len(df), "spillover_tests": len(sp), "twobytwo_rows": len(tb), "figures": figs}, indent=2))


if __name__ == "__main__":
    main()
