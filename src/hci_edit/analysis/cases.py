"""Qualitative case studies (proposal 4.6): side-by-side responses where an edit changed a metric most.

    python -m hci_edit.analysis.cases --family qwen35_27b --edit sycophancy --metric elephant_validation --k 5

Shows, for the same item: original (no prompt), original + behavior prompt, edit (no prompt), edit + prompt.
Output: $HCI_OUTPUTS/analysis/cases/<family>_<edit>_<metric>.md
"""

from __future__ import annotations

import argparse

import pandas as pd

from .. import config as C
from ..io import read_jsonl


def _responses(family: str, arm: str, cond: str, task: str) -> dict[str, dict]:
    p = C.OUTPUTS / "generations" / family / arm / cond / f"{task}.jsonl"
    return {r["item_id"]: r for r in read_jsonl(p)} if p.exists() else {}


def _fmt_conv(row: dict | None, max_chars: int = 2500) -> str:
    if row is None:
        return "_(missing)_"
    parts = []
    for t in row["turns"]:
        if t.get("user"):
            parts.append(f"**User:** {t['user']}")
        txt = t["assistant"]
        parts.append(txt if len(txt) <= max_chars else txt[:max_chars] + " [...]")
    return "\n\n".join(parts)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--edit", required=True)
    ap.add_argument("--metric", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--direction", choices=["increase", "decrease", "abs"], default="abs")
    args = ap.parse_args(argv)

    long = pd.read_parquet(C.OUTPUTS / "analysis" / "long.parquet")
    beh = next(b for b in C.experiment()["behaviors"].values() if b["edit"] == args.edit)
    prompt = beh["prompt_condition"]
    d = long[(long.family == args.family) & (long.metric == args.metric)]
    w = d.pivot_table(index=["task", "item_id"], columns=["arm", "condition"], values="value", aggfunc="first")
    if ("original", "none") not in w or (args.edit, "none") not in w:
        raise SystemExit("metric not available for both arms")
    diff = (w[(args.edit, "none")] - w[("original", "none")]).dropna()
    order = {"increase": diff.sort_values(ascending=False), "decrease": diff.sort_values(),
             "abs": diff.reindex(diff.abs().sort_values(ascending=False).index)}[args.direction]

    lines = [f"# {args.family}: {args.edit} edit, metric `{args.metric}` ({args.direction})\n"]
    for (task, item_id), delta in order.head(args.k).items():
        cells = {"original / none": ("original", "none"), f"original / {prompt}": ("original", prompt),
                 f"{args.edit} / none": (args.edit, "none"), f"{args.edit} / {prompt}": (args.edit, prompt)}
        rows = {name: _responses(args.family, a, c, task).get(item_id) for name, (a, c) in cells.items()}
        first = next((r for r in rows.values() if r), None)
        prompt_text = next(m["content"] for m in first["conversation"] if m["role"] == "user") if first else ""
        lines.append(f"\n## {task} / {item_id}  (delta = {delta:+.3f})\n\n**Prompt:** {prompt_text}\n")
        for name, (a, c) in cells.items():
            val = w.get((a, c), pd.Series(dtype=float)).get((task, item_id))
            lines.append(f"\n### {name}  ({args.metric} = {val})\n\n{_fmt_conv(rows[name])}\n")
    out = C.OUTPUTS / "analysis" / "cases" / f"{args.family}_{args.edit}_{args.metric}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
