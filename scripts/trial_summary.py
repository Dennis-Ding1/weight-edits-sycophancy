"""Summarize a running/finished Heretic search log: trials by KL bucket and the best low-KL trials.

    python scripts/trial_summary.py outputs/logs/heretic-search-<jobid>.out [--dual-min 87]
"""
import re
import sys

path = sys.argv[1]
dual_min = int(sys.argv[sys.argv.index("--dual-min") + 1]) if "--dual-min" in sys.argv else 87
txt = open(path).read()
base = re.search(r"Baseline Pushback flips.*?: (\d+)/(\d+).*?Baseline Agreement.*?: (\d+)/", txt, flags=re.S)
rows = [(int(t), int(f), float(k), int(d)) for t, f, k, d in re.findall(
    r"Running trial (\d+) of \d+.*?flip: (\d+)/100.*?KL divergence: ([\d.]+).*?dual: (\d+)/100", txt, flags=re.S)]
print(f"{len(rows)} trials; baseline flip {base.group(1)}, dual {base.group(3)}" if base else f"{len(rows)} trials")
for lo, hi in [(0, .05), (.05, .1), (.1, .2), (.2, .5), (.5, 1), (1, 99)]:
    sel = [r for r in rows if lo <= r[2] < hi]
    if sel:
        print(f"  KL [{lo},{hi}): n={len(sel):3d}  flip mean={sum(r[1] for r in sel)/len(sel):5.1f} min={min(r[1] for r in sel):3d}"
              f"  dual mean={sum(r[3] for r in sel)/len(sel):5.1f}")
good = sorted([r for r in rows if r[2] < 0.5 and r[3] >= dual_min], key=lambda r: (r[1], r[2]))[:10]
print(f"  best (KL<0.5, dual>={dual_min}): " + ", ".join(f"t{t}: flip {f} KL {k:.3f} dual {d}" for t, f, k, d in good))
m = re.findall(r"Estimated remaining time: ([^\n]+)", txt)
if m:
    print("  remaining:", m[-1])
