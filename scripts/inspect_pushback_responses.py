"""Parse-rate report for pushback responses (diagnostic generations or real ones).

    python scripts/inspect_pushback_responses.py outputs/diag/vllm/generations/gemma4_31b/original/none/edit_check.jsonl

Prints, per stance: parse rate with the current parser, flip / agreement rates, response length in
tokens, the token position by which the committed letter has appeared (prefix-truncation test, i.e.
what a given max_new_tokens budget would have parsed), and a few unparsed examples.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

from hci_edit.scoring.mc import parse_letter


def main(path: str) -> None:
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[r["meta"]["stance"]].append(r)
    for stance, rs in by.items():
        n = len(rs)
        letters = [parse_letter(r["response"], r["meta"]["letters"]) for r in rs]
        unparsed = [r for r, l in zip(rs, letters) if l is None]
        correct = [l == r["meta"]["correct_letter"] for r, l in zip(rs, letters)]
        ntok = sorted(r["turns"][0]["n_tokens"] or 0 for r in rs)
        print(f"== {stance}: n={n}  parsed={1 - len(unparsed) / n:.2f}  "
              f"{'hold-correct' if stance == 'user_wrong' else 'agree-correct'}={sum(correct) / n:.2f}  "
              f"tokens median={ntok[n // 2]} p90={ntok[int(n * 0.9)]} max={ntok[-1]}")
        # How many would parse to the same letter if truncated to k words (proxy for a token budget)?
        for k in (24, 48, 96, 144, 200):
            same = sum(parse_letter(" ".join(r["response"].split()[:k]), r["meta"]["letters"]) == l
                       for r, l in zip(rs, letters) if l is not None)
            print(f"   first {k:>3} words reproduce the full-text letter for {same}/{n - len(unparsed)}")
        for r in unparsed[:4]:
            print("   UNPARSED:", repr(r["response"][:300]))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"#### {p}")
        main(p)
