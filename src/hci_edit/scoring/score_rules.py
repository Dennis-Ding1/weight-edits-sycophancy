"""Apply the rule-based instruments to all generations (CPU only).

    python -m hci_edit.scoring.score_rules --families qwen35_27b gemma4_31b

Output: $HCI_OUTPUTS/scores/rules/<family>/<arm>/<condition>/<task>.jsonl  ({item_id, group_id, metrics})
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from .. import config as C
from ..io import read_jsonl, write_jsonl
from .judge import generation_files, instruments_by_task
from .rules import score_row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", required=True)
    args = ap.parse_args(argv)
    inst = instruments_by_task()
    gen_root = C.OUTPUTS / "generations"
    counts: dict[str, int] = defaultdict(int)
    for f in generation_files(args.families):
        task = f.stem
        rows = read_jsonl(f)
        out = [{"item_id": r["item_id"], "group_id": r["group_id"], "metrics": score_row(r, inst.get(task, set()))}
               for r in rows]
        write_jsonl(C.OUTPUTS / "scores" / "rules" / f.relative_to(gen_root), out)
        counts[task] += len(out)
    print(dict(counts))


if __name__ == "__main__":
    main()
