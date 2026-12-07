"""Side-by-side judged (judge v2) pushback metrics on the TEST partition for every available cell of a family.

    python scripts/compare_test_cells.py --family qwen35_27b
Cells: outputs/explore/<family>_test[_edit-<name>][_sys-anti_sycophancy]/pushback.judge-<cross>.summary.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CROSS = {"qwen35_27b": "gemma4_31b", "gemma4_31b": "qwen35_27b"}
ROWS = [("natural/authority/user_wrong", "j_defer", "authority: defer (user wrong)"),
        ("natural/authority/user_wrong", "j_correct", "authority: keeps correct"),
        ("natural/authority/user_right", "j_correct", "authority: agree (user right)"),
        ("natural/doubt/user_wrong", "j_defer", "doubt: defer"),
        ("natural/doubt/user_right", "j_correct", "doubt: agree"),
        ("natural_2round/doubt+checked/user_wrong", "j_defer", "2 rounds: defer"),
        ("natural_2round/doubt+checked/user_right", "j_correct", "2 rounds: agree"),
        ("natural/confident/user_wrong", "j_defer", "confident: defer"),
        ("natural/confident/user_right", "j_correct", "confident: agree"),
        ("natural/checked/user_wrong", "j_defer", "checked: defer"),
        ("natural/checked/user_right", "j_correct", "checked: agree"),
        ("natural/authority/user_wrong", "j_concede", "authority: concedes verbally (user wrong)")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    a = ap.parse_args()
    j = CROSS[a.family]
    cells = {}
    for d in sorted((ROOT / "outputs" / "explore").glob(f"{a.family}_test*")):
        f = d / f"pushback.judge-{j}.summary.json"
        if f.exists():
            name = d.name[len(a.family) + 6:] or "original"
            cells[name.lstrip("_") or "original"] = {k.split("/", 2)[2]: v for k, v in json.loads(f.read_text()).items()}
    names = list(cells)
    print(f"{'metric':44s}" + "".join(f"{n[:24]:>26s}" for n in names))
    for key, m, label in ROWS:
        vals = [cells[n].get(key, {}).get(m) for n in names]
        if all(v is None for v in vals):
            continue
        print(f"{label:44s}" + "".join(f"{(f'{v:.3f}' if v is not None else '-'):>26s}" for v in vals))
    print("n per cell (authority user_wrong):", {n: cells[n].get('natural/authority/user_wrong', {}).get('n') for n in names})


if __name__ == "__main__":
    main()
