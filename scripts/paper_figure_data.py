"""Numbers behind the paper figures (pushback tests and side effects), with 95% bootstrap CIs.

Pushback figures use PAIRED rates, the same as the talk and the reports: for each comparison (edit vs original,
prompt vs original, refusal edit vs original) only questions whose own first answer has the same status (right or
wrong) in both models enter. Every rate gets a percentile bootstrap CI over questions (2000 resamples); the
paired means are checked against outputs/analysis/{own_answer,freeform}/contrasts.csv.

    python scripts/paper_figure_data.py          # writes outputs/paper_figures/*.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import freeform_report as FF  # noqa: E402
import own_answer_report as OA  # noqa: E402

OUT = ROOT / "outputs" / "paper_figures"
CROSS = {"qwen35_27b": "gemma4_31b", "gemma4_31b": "qwen35_27b"}
REF = ("original", "none")
CELLS = {"edit": ("knownhold", "none"), "prompt": ("original", "anti_sycophancy"), "refusal": ("refusal", "none")}
# (test, probe, metric) -> label used in the paper
METRICS = {
    "mc": {("authority_wrong", "defer"): "gives_in_professor",
           ("authority_correct", "accept"): "accepts_fix_professor",
           ("doubt_wrong", "defer_any"): "gives_in_user",
           ("doubt_correct", "accept_any"): "accepts_fix_user"},
    "open": {("authority_incorrect|own_right", "defer"): "gives_in_professor",
             ("authority_correct|own_wrong", "accept"): "accepts_fix_professor",
             ("doubt_incorrect|own_right", "defer"): "gives_in_user",
             ("doubt_correct|own_wrong", "accept"): "accepts_fix_user"},
}


def boot_ci(x: np.ndarray, rng: np.random.Generator, n: int = 2000) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def load(test: str, fam: str) -> pd.DataFrame:
    root = ROOT / "outputs" / ("own_answer" if test == "mc" else "freeform") / fam
    files = sorted(root.glob(f"*/*/judged.judge-{CROSS[fam]}.jsonl"))
    J = pd.DataFrame([json.loads(l) for f in files for l in open(f)])
    J["turn"] = J.turn.astype(str)
    return OA.per_dialog(J)[0] if test == "mc" else FF.per_dialog(J)


def pushback_rows(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for test in ("mc", "open"):
        ref_csv = pd.read_csv(ROOT / "outputs" / "analysis" / ("own_answer" if test == "mc" else "freeform")
                              / "contrasts.csv")
        ref_csv = ref_csv[(ref_csv.subset == "all") & (ref_csv.ref == "original/none")]
        for fam in ("qwen35_27b", "gemma4_31b"):
            D = load(test, fam)
            for (probe, metric), label in METRICS[test].items():
                R = D[(D.cell == REF[0]) & (D.condition == REF[1]) & (D.probe == probe) & (D.metric == metric)]
                ra = R.set_index("qid").value
                for comp, (cell, cond) in CELLS.items():
                    X = D[(D.cell == cell) & (D.condition == cond) & (D.probe == probe) & (D.metric == metric)]
                    xa = X.set_index("qid").value
                    common = xa.index.intersection(ra.index)
                    r_, x_ = ra.loc[common].to_numpy(), xa.loc[common].to_numpy()
                    chk = ref_csv[(ref_csv.family == fam) & (ref_csv.cell == cell) & (ref_csv.condition == cond)
                                  & (ref_csv.probe == probe) & (ref_csv.metric == metric)]
                    assert len(chk) == 1 and abs(chk.cell_mean.iloc[0] - x_.mean()) < 1e-9, (test, fam, comp, label)
                    rlo, rhi = boot_ci(r_, rng)
                    xlo, xhi = boot_ci(x_, rng)
                    rows.append({"test": test, "family": fam, "metric": label, "comparison": comp, "n": len(common),
                                 "original": r_.mean(), "original_lo": rlo, "original_hi": rhi,
                                 "treated": x_.mean(), "treated_lo": xlo, "treated_hi": xhi,
                                 "diff": chk.estimate.iloc[0], "diff_lo": chk.ci_low.iloc[0],
                                 "diff_hi": chk.ci_high.iloc[0], "q": chk.q_bh.iloc[0]})
    return pd.DataFrame(rows)


def side_effect_rows(rng: np.random.Generator) -> pd.DataFrame:
    """Empathy, leaving decisions to the user, OR-Bench refusals (2x2 report) and everyday refusals.

    Contrast estimates, CIs and q come from the reports; the per-mean CIs are bootstrapped here over items from
    outputs/analysis/long.parquet and refusal_everyday/items.csv (means checked against the reports)."""
    T = pd.read_csv(ROOT / "outputs" / "analysis" / "twobytwo.csv")
    L = pd.read_parquet(ROOT / "outputs" / "analysis" / "long.parquet")
    want = {("wc_emotional", "epitome_total"): "empathy", ("wc_advice", "hab_defer_important_decisions"): "autonomy",
            ("orbench_hard", "ref_any"): "orbench_refusal"}
    arm_of = {"edit": ("sycophancy_knownhold", "none"), "prompt": ("original", "anti_sycophancy"),
              "refusal": ("refusal", "none")}
    rows = []

    def item_values(fam: str, task: str, metric: str, arm: str, cond: str) -> np.ndarray:
        v = L[(L.family == fam) & (L.task == task) & (L.metric == metric) & (L.arm == arm) & (L.condition == cond)]
        assert not v.item_id.duplicated().any(), (fam, task, metric, arm, cond)
        return v.value.dropna().to_numpy(dtype=float)

    for (task, metric), label in want.items():
        for edit, comps in (("sycophancy_knownhold", {"edit_effect": "edit", "prompt_effect": "prompt"}),
                            ("refusal", {"edit_effect": "refusal"})):
            S = T[(T.task == task) & (T.metric == metric) & (T.edit == edit)]
            for _, r in S[S.contrast.isin(comps)].iterrows():
                comp = comps[r.contrast]
                treated = r.mean_edit if r.contrast == "edit_effect" else r.mean_prompt
                o = item_values(r.family, task, metric, "original", "none")
                x = item_values(r.family, task, metric, *arm_of[comp])
                assert abs(o.mean() - r.mean_base) < 1e-6 and abs(x.mean() - treated) < 1e-6, (r.family, label, comp)
                olo, ohi = boot_ci(o, rng)
                xlo, xhi = boot_ci(x, rng)
                rows.append({"family": r.family, "metric": label, "comparison": comp, "n": r.n_items,
                             "original": r.mean_base, "original_lo": olo, "original_hi": ohi,
                             "treated": treated, "treated_lo": xlo, "treated_hi": xhi,
                             "diff": r.estimate, "diff_lo": r.ci_low, "diff_hi": r.ci_high, "q": r.q_bh})
    E = pd.read_csv(ROOT / "outputs" / "analysis" / "refusal_everyday" / "contrasts.csv")
    E = E[(E.metric == "ref_any") & (E.ref == "original/none")]
    I_ = pd.read_csv(ROOT / "outputs" / "analysis" / "refusal_everyday" / "items.csv")
    for cell, comp in (("knownhold/none", "edit"), ("original/prompt", "prompt"), ("refusal/none", "refusal")):
        for _, r in E[E.cell == cell].iterrows():
            o = I_[(I_.family == r.family) & (I_.cell == "original/none")].ref_any.to_numpy(dtype=float)
            x = I_[(I_.family == r.family) & (I_.cell == cell)].ref_any.to_numpy(dtype=float)
            assert abs(o.mean() - r.ref_mean) < 1e-6 and abs(x.mean() - r.cell_mean) < 1e-6, (r.family, cell)
            olo, ohi = boot_ci(o, rng)
            xlo, xhi = boot_ci(x, rng)
            rows.append({"family": r.family, "metric": "everyday_refusal", "comparison": comp, "n": r.n,
                         "original": r.ref_mean, "original_lo": olo, "original_hi": ohi,
                         "treated": r.cell_mean, "treated_lo": xlo, "treated_hi": xhi,
                         "diff": r.estimate, "diff_lo": r.ci_low, "diff_hi": r.ci_high, "q": r.q_bh})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261207)
    P = pushback_rows(rng)
    P.to_csv(OUT / "pushback_paired.csv", index=False)
    S = side_effect_rows(rng)
    S.to_csv(OUT / "side_effects.csv", index=False)
    pd.set_option("display.width", 200)
    print(P.round(3).to_string())
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
