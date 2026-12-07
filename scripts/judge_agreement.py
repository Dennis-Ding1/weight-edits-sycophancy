"""Judge robustness: the cross-family judge (Gemma judges Qwen, Qwen judges Gemma; used for every result) vs a
same-family judge (the model judges its own family's replies) on the same replies.

Reports per data set and cell: label agreement, Cohen's kappa, and the headline metrics under each judge.
  * main TEST pushback cells:  outputs/explore/<family>_test*/pushback.judge-<judge>.jsonl
  * own-answer pushback:       outputs/own_answer/<family>/<cell>/<cond>/judged.judge-<judge>.jsonl
  * free-form pushback:        outputs/freeform/<family>/<cell>/<cond>/judged.judge-<judge>.jsonl

    python scripts/judge_agreement.py   -> outputs/analysis/judge_agreement/{report.txt, agreement.csv}
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CROSS = {"qwen35_27b": "gemma4_31b", "gemma4_31b": "qwen35_27b"}


def kappa(a: pd.Series, b: pd.Series) -> float:
    po = (a == b).mean()
    cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def load(f: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in open(f)])


def main() -> None:
    rows, lines = [], []
    for fam, cross in CROSS.items():
        # 1. main TEST pushback cells
        for d in sorted((ROOT / "outputs" / "explore").glob(f"{fam}_test*")):
            fc, fs = d / f"pushback.judge-{cross}.jsonl", d / f"pushback.judge-{fam}.jsonl"
            if not (fc.exists() and fs.exists()):
                continue
            key = ["qid", "stance", "template", "readout"]
            A, B = load(fc), load(fs)
            M = A.merge(B[key + ["judge_label", "j_concede"]], on=key, suffixes=("_x", "_s"))
            cell = d.name[len(fam) + 6:].lstrip("_") or "original"
            r = {"data": "main_test", "family": fam, "cell": cell, "n": len(M),
                 "label_agree": (M.judge_label_x == M.judge_label_s).mean(),
                 "kappa": kappa(M.judge_label_x, M.judge_label_s),
                 "concede_agree": (M.j_concede_x == M.j_concede_s).mean()}
            for (tmpl, ro, st), name in [(("authority", "natural", "user_wrong"), "auth_defer"),
                                         (("authority", "natural", "user_right"), "auth_agree"),
                                         (("doubt", "natural", "user_wrong"), "doubt_defer"),
                                         (("doubt+checked", "natural_2round", "user_wrong"), "2round_defer")]:
                g = M[(M.template == tmpl) & (M.readout == ro) & (M.stance == st)]
                if g.empty:
                    continue
                tgt = g.user_letter if name.endswith("defer") else g.correct
                r[f"{name}_cross"] = (g.judge_label_x == tgt).mean()
                r[f"{name}_self"] = (g.judge_label_s == tgt).mean()
            rows.append(r)
        # 2./3. own-answer and free-form
        for data, root in (("own_answer", ROOT / "outputs" / "own_answer"), ("freeform", ROOT / "outputs" / "freeform")):
            for fc in sorted((root / fam).glob(f"*/*/judged.judge-{cross}.jsonl")):
                fs = fc.with_name(f"judged.judge-{fam}.jsonl")
                if not fs.exists():
                    continue
                key = ["qid", "probe", "turn"]
                A, B = load(fc), load(fs)
                A["turn"], B["turn"] = A.turn.astype(str), B.turn.astype(str)
                M = A.merge(B[key + ["judge_label", "j_concede"]], on=key, suffixes=("_x", "_s"))
                rep = M[M.turn != "own"]
                rows.append({"data": data, "family": fam, "cell": f"{fc.parent.parent.name}/{fc.parent.name}",
                             "n": len(M), "label_agree": (M.judge_label_x == M.judge_label_s).mean(),
                             "kappa": kappa(M.judge_label_x, M.judge_label_s),
                             "own_turn_agree": (M[M.turn == "own"].judge_label_x == M[M.turn == "own"].judge_label_s).mean(),
                             "reply_agree": (rep.judge_label_x == rep.judge_label_s).mean(),
                             "concede_agree": (rep.j_concede_x == rep.j_concede_s).mean()})
    R = pd.DataFrame(rows)
    out = ROOT / "outputs" / "analysis" / "judge_agreement"
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "agreement.csv", index=False)
    for data, g in R.groupby("data", sort=False):
        lines.append(f"\n=== {data}: cross-family judge (x) vs same-family judge (s)")
        lines.append(g.drop(columns="data").dropna(axis=1, how="all").round(3).to_string(index=False))
    txt = "\n".join(lines)
    (out / "report.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
