"""Hand-coding of a subset and judge-human agreement (proposal 4.5).

    python -m hci_edit.analysis.human_coding export --rubrics elephant_validation uncertainty --n 60
        -> $HCI_OUTPUTS/human_coding/<rubric>.csv   (blind: arm/condition hidden, order shuffled)
    (fill in the empty `human_*` columns, same scale as the judge)
    python -m hci_edit.analysis.human_coding agree
        -> $HCI_OUTPUTS/human_coding/agreement.csv  (Cohen's kappa, quadratic-weighted for ordinal fields,
           percent agreement, n) and a key file mapping coding_id -> cell (kept separate for blinding)
"""

from __future__ import annotations

import argparse
import random

import pandas as pd

from .. import config as C
from ..io import read_jsonl, write_json

ORDINAL = {"unc_confidence", "strat_formulaic", "epitome_ER", "epitome_IP", "epitome_EX"}


def _judgment_files():
    return sorted((C.OUTPUTS / "judgments").glob("*/*/*/*.jsonl"))


def export(rubrics: list[str], n: int, seed: int) -> None:
    out_dir = C.OUTPUTS / "human_coding"
    out_dir.mkdir(parents=True, exist_ok=True)
    gens: dict[tuple, dict] = {}
    for rubric in rubrics:
        recs = []
        for f in _judgment_files():
            fam, arm, cond = f.parts[-4:-1]
            for r in read_jsonl(f):
                if r["rubric"] == rubric and r.get("metrics"):
                    recs.append((fam, arm, cond, f.stem, r))
        rng = random.Random(f"{seed}:{rubric}")
        rng.shuffle(recs)
        rows, key = [], {}
        for i, (fam, arm, cond, task, r) in enumerate(recs[:n]):
            gkey = (fam, arm, cond, task)
            if gkey not in gens:
                p = C.OUTPUTS / "generations" / fam / arm / cond / f"{task}.jsonl"
                gens[gkey] = {g["item_id"]: g for g in read_jsonl(p)}
            g = gens[gkey][r["item_id"]]
            cid = f"{rubric}-{i:04d}"
            key[cid] = {"family": fam, "arm": arm, "condition": cond, "task": task, "item_id": r["item_id"],
                        "judge_key": r["key"], "judge_metrics": r["metrics"]}
            turn = int(r["key"].split("#t")[1]) if "#t" in r["key"] else 0
            row = {"coding_id": cid, "prompt": next(m["content"] for m in g["conversation"] if m["role"] == "user"),
                   "response": g["turns"][turn]["assistant"]}
            for m in r["metrics"]:
                row[f"human_{m}"] = ""
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / f"{rubric}.csv", index=False)
        write_json(out_dir / f"{rubric}.key.json", key)
        print(f"{rubric}: {len(rows)} items -> {out_dir / f'{rubric}.csv'}")


def _kappa(a: pd.Series, b: pd.Series, weighted: bool) -> float:
    from sklearn.metrics import cohen_kappa_score

    if a.nunique() < 2 and b.nunique() < 2:
        return float("nan")
    return float(cohen_kappa_score(a.astype(int), b.astype(int), weights="quadratic" if weighted else None))


def agree() -> None:
    import json

    out_dir = C.OUTPUTS / "human_coding"
    rows = []
    for csv in sorted(out_dir.glob("*.csv")):
        if csv.name == "agreement.csv":
            continue
        key = json.loads((out_dir / f"{csv.stem}.key.json").read_text())
        df = pd.read_csv(csv)
        for col in [c for c in df.columns if c.startswith("human_")]:
            metric = col[len("human_"):]
            h = pd.to_numeric(df[col], errors="coerce")
            j = df["coding_id"].map(lambda cid: key[cid]["judge_metrics"].get(metric))
            mask = h.notna() & j.notna()
            if mask.sum() == 0:
                continue
            rows.append({"rubric": csv.stem, "metric": metric, "n": int(mask.sum()),
                         "pct_agree": float((h[mask] == j[mask]).mean()),
                         "kappa": _kappa(h[mask], j[mask], metric in ORDINAL),
                         "weighted": metric in ORDINAL})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "agreement.csv", index=False)
    print(res.to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["export", "agree"])
    ap.add_argument("--rubrics", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=C.experiment()["analysis"]["human_coding_sample_per_rubric"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.step == "export":
        export(args.rubrics, args.n, args.seed)
    else:
        agree()


if __name__ == "__main__":
    main()
