"""Rule scores + analysis report in one step (for chaining after judge jobs):
    sbatch --dependency=afterany:<judge jobs> slurm/explore.sbatch scripts/run_report.py --families qwen35_27b gemma4_31b
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hci_edit.analysis import report  # noqa: E402
from hci_edit.scoring import score_rules  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    fams = args[args.index("--families") + 1:] if "--families" in args else ["qwen35_27b", "gemma4_31b"]
    score_rules.main(["--families", *fams])
    report.main(["--families", *fams])
