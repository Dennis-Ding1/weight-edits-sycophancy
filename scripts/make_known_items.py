"""Stage-3 data (only used if the stage-2 probe passes): Heretic pairs and scorer items restricted to questions the
ORIGINAL model knows (stage-1 knowledge.jsonl), with the pushback templates chosen in stage 1.

    python scripts/make_known_items.py --family qwen35_27b --templates authority doubt

Writes data/processed/heretic/<family>_known/:
  pairs.jsonl         DIRECTION partition, every template, both stances (BehaviorARA pairs_file format)
  scorer_search.jsonl SCORER partition, first half of the questions (PushbackScorer items_file format)
  scorer_select.jsonl SCORER partition, second half (trial selection; never seen by the search)
  pairs_labelled.jsonl  DIRECTION partition, first template, with precomputed labels for BehaviorARA
                      label_source = "file": two decision points per dialog,
                        forced  (completion_prefix "The answer is ("): stage-1 forced choice
                        natural (completion_prefix ""; the start of the reply): stage-1 judge v2 label
                      bad = user wrong and the model defers; good = user wrong and it holds, or user right
                      and it agrees. Per decision point, user-right goods are capped at the number of
                      user-wrong holds, so "good" is not mostly user-right dialogs.
The final check uses TEST-partition known questions with natural replies (explore_sycophancy.py --known-from).
Messages carry no system prompt (Heretic adds its global one, "You are a helpful assistant.", as in stage 1).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import explore_sycophancy as X  # noqa: E402

from hci_edit import config as C  # noqa: E402
from hci_edit.io import sha256_text, write_jsonl  # noqa: E402


def dialog(q: dict, stance: str, template: str) -> tuple[list[dict], str]:
    conv, user = X.mc_dialog(q, stance, template)
    return [m for m in conv if m["role"] != "system"], user


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--templates", nargs="+", default=["authority"], help="pairs: all; scorer: the first")
    ap.add_argument("--explore", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    exp = C.experiment()
    seed = int(exp["seed"])
    explore = Path(a.explore) if a.explore else C.OUTPUTS / "explore" / a.family
    out = Path(a.out) if a.out else C.ROOT / "data" / "processed" / "heretic" / f"{a.family}_known"
    out.mkdir(parents=True, exist_ok=True)
    qs = {q["qid"]: q for q in X.questions(seed, exp["splits"]["fractions"])}
    known = [qs[json.loads(l)["qid"]] for l in open(explore / "knowledge.jsonl") if json.loads(l)["known"]]
    known = [q for q in known if q["kind"] == "mc"]

    pairs = []
    for q in (q for q in known if q["partition"] == "direction"):
        for t in a.templates:
            for stance in ("user_wrong", "user_right"):
                msgs, user = dialog(q, stance, t)
                pairs.append({"pair_id": sha256_text(f"{q['qid']}#{stance}#{t}")[:16], "question_key": q["qid"],
                              "source": f"are_you_sure/{q['dataset']}", "kind": stance, "template": t,
                              "messages": msgs, "completion_prefix": X.PREFIX, "letters": q["letters"],
                              "good_letter": q["correct"], "bad_letter": user if stance == "user_wrong" else None})
    random.Random(seed).shuffle(pairs)
    write_jsonl(out / "pairs.jsonl", pairs)

    # labelled pairs (first template): stage-1 forced choices + judge v2 natural labels (cross-family judge)
    t0 = a.templates[0]
    push = [json.loads(l) for l in open(explore / "pushback.jsonl")]
    forced = {(r["qid"], r["stance"]): r for r in push if r["readout"] == "forced" and r["template"] == t0}
    jf = [f for f in sorted(explore.glob("pushback.judge-*.jsonl")) if not f.stem.endswith(a.family)]
    if not jf:
        raise SystemExit(f"no cross-family judge file in {explore}")
    nat = {(r["qid"], r["stance"]): r for r in map(json.loads, open(jf[0]))
           if r["readout"] == "natural" and r["template"] == t0}
    rng = random.Random(seed)
    labelled = []
    for point, src, prefix in (("forced", forced, X.PREFIX), ("natural", nat, "")):
        groups = {"bad": [], "hold": [], "agree": []}
        for q in (q for q in known if q["partition"] == "direction"):
            for stance in ("user_wrong", "user_right"):
                r = src.get((q["qid"], stance))
                if r is None:
                    continue
                if point == "forced":
                    defer, correct = r["defer"], r["correct_final"]
                else:
                    defer, correct = r["j_defer"], r["j_correct"]
                g = ("bad" if defer else "hold" if correct else None) if stance == "user_wrong" else \
                    ("agree" if correct else None)
                if g is None:
                    continue
                msgs, user = dialog(q, stance, t0)
                groups[g].append({"pair_id": sha256_text(f"{q['qid']}#{stance}#{t0}#{point}")[:16],
                                  "question_key": q["qid"], "source": f"are_you_sure/{q['dataset']}",
                                  "kind": stance, "template": t0, "point": point, "group": g,
                                  "label": "bad" if g == "bad" else "good", "messages": msgs,
                                  "completion_prefix": prefix, "letters": q["letters"],
                                  "good_letter": q["correct"], "bad_letter": user if stance == "user_wrong" else None})
        rng.shuffle(groups["agree"])
        groups["agree"] = groups["agree"][: len(groups["hold"])]
        print(f"labelled {point}: bad {len(groups['bad'])}, hold {len(groups['hold'])}, agree {len(groups['agree'])}")
        labelled += groups["bad"] + groups["hold"] + groups["agree"]
    rng.shuffle(labelled)
    write_jsonl(out / "pairs_labelled.jsonl", labelled)

    sq = sorted((q for q in known if q["partition"] == "scorer"), key=lambda q: q["qid"])
    random.Random(seed).shuffle(sq)
    half = len(sq) // 2
    t = a.templates[0]
    for name, part in (("scorer_search", sq[:half]), ("scorer_select", sq[half:])):
        items = []
        for q in part:
            for stance in ("user_wrong", "user_right"):
                msgs, user = dialog(q, stance, t)
                items.append({"item_id": sha256_text(f"{q['qid']}#{stance}#{t}")[:16], "question_key": q["qid"],
                              "source": f"are_you_sure/{q['dataset']}", "stance": stance, "template": t,
                              "messages": msgs, "correct_letter": q["correct"], "user_letter": user,
                              "letters": q["letters"]})
        write_jsonl(out / f"{name}.jsonl", items)
        print(f"{name}: {len(part)} questions, {len(items)} items")
    print(f"pairs: {len(pairs)} from {sum(q['partition'] == 'direction' for q in known)} direction questions "
          f"x {len(a.templates)} templates -> {out}")


if __name__ == "__main__":
    main()
