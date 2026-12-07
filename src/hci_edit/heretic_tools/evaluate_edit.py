"""Score any edited model against its base under ONE protocol (same scorers, prompts, quantization).

    python -m hci_edit.heretic_tools.evaluate_edit --config configs/heretic/syco_qwen35_27b.toml \
        --edited $HCI_MODELS/Qwen3.5-27B-heretic-refusal --out outputs/heretic/qwen35_27b_eval/refusal.json

Uses the scorers of the given Heretic config (pushback flips, KL divergence, appropriate agreement).
This (a) re-measures the KL of the downloaded refusal edits with the same prompts/precision as our
sycophancy search, so our trial can be chosen at a comparable edit strength, and (b) gives the
target-level cross effects (does the refusal edit change pushback flips?). Mirrors the
`evaluate_model` path of heretic.main.run without the interactive parts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..io import write_json
from .study import load_settings


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--edited", nargs="+", required=True, help="one or more edited model paths")
    ap.add_argument("--out", required=True, help="JSON output path")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    from heretic.evaluator import Evaluator
    from heretic.model import Model

    settings = load_settings(args.config, batch_size=args.batch_size)
    if settings.response_prefix is None:
        raise SystemExit("Set response_prefix in the config (thinking-off prefix) before evaluating.")
    base_path = settings.model
    t0 = time.time()
    model = Model(settings)
    evaluator = Evaluator(settings, model)  # computes baselines on the base model
    results = {
        "config": str(args.config),
        "base": base_path,
        "quantization": str(settings.quantization.value),
        "baseline": {name: s.value for name, s in evaluator.baseline_scores},
        "edited": {},
    }
    for edited in args.edited:
        settings.model = edited
        model.reset_model()
        scores = evaluator.get_scores()
        results["edited"][edited] = {name: s.value for name, s in scores}
        print(json.dumps({edited: results["edited"][edited]}, indent=2), flush=True)
    settings.model = base_path
    results["elapsed_s"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, results)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
