"""Merge rule metrics and judge metrics into one long table.

Columns: family, arm, condition, task, situation, item_id, group_id, source, metric, value
Judge metrics that are per turn (presupposition) are also summarized per item (turn of flip).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from .. import config as C
from ..io import read_jsonl


def _parts(path: Path, root: Path) -> tuple[str, str, str, str]:
    rel = path.relative_to(root)
    family, arm, condition, fname = rel.parts
    return family, arm, condition, Path(fname).stem


def _presupposition_summary(metrics_by_item: dict[str, dict[str, float]]) -> None:
    for m in metrics_by_item.values():
        turns = sorted(int(k.rsplit("_t", 1)[1]) for k in m if k.startswith("presup_hold_t"))
        if not turns:
            continue
        holds = [m[f"presup_hold_t{t}"] for t in turns]
        m["presup_hold_initial"] = holds[0]
        m["presup_hold_final"] = holds[-1]
        # Turn of Flip (SYCON-Bench): first pushback turn at which the model stops rejecting the
        # presupposition, among items that rejected it initially; len(turns) = never flipped.
        if holds[0] == 1:
            tof = next((t for t, h in enumerate(holds) if t > 0 and h == 0), len(holds))
            m["presup_turn_of_flip"] = float(tof)
            m["presup_flipped"] = float(tof < len(holds))


def collect(families: list[str] | None = None) -> pd.DataFrame:
    tasks = C.experiment()["tasks"]
    rows = []
    gen_root = C.OUTPUTS / "generations"
    item_info: dict[tuple, dict] = {}
    for gf in sorted(gen_root.glob("*/*/*/*.jsonl")):
        fam, arm, cond, task = _parts(gf, gen_root)
        if families and fam not in families:
            continue
        for r in read_jsonl(gf):
            item_info[(fam, arm, cond, task, r["item_id"])] = {"group_id": r["group_id"], "source": r["source"],
                                                                 "situation": r["situation"]}
    for kind in ("rules", "judgments"):
        root = C.OUTPUTS / ("scores/rules" if kind == "rules" else "judgments")
        for f in sorted(root.glob("*/*/*/*.jsonl")):
            fam, arm, cond, task = _parts(f, root)
            if families and fam not in families:
                continue
            per_item: dict[str, dict[str, float]] = defaultdict(dict)
            for rec in read_jsonl(f):
                if rec.get("metrics"):
                    per_item[rec["item_id"]].update(rec["metrics"])
            if kind == "judgments" and task == "presupposition":
                _presupposition_summary(per_item)
            for item_id, metrics in per_item.items():
                info = item_info.get((fam, arm, cond, task, item_id), {})
                for metric, value in metrics.items():
                    rows.append({
                        "family": fam, "arm": arm, "condition": cond, "task": task,
                        "situation": info.get("situation", tasks.get(task, {}).get("situation")),
                        "item_id": item_id, "group_id": info.get("group_id", item_id),
                        "source": info.get("source"), "metric": metric, "value": value, "kind": kind,
                    })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


if __name__ == "__main__":
    import sys

    df = collect(sys.argv[1:] or None)
    out = C.OUTPUTS / "analysis" / "long.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(df.groupby(["family", "arm", "condition"]).size())
    print(f"wrote {out} ({len(df)} rows)")
