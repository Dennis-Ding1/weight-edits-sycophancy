"""End-to-end check of the Heretic plugins on a tiny random model, on CPU (heretic env).

    python -m hci_edit.download models --tests      # once, on the login node
    pytest -m heretic tests/test_heretic_integration.py

Runs a real 2-trial Heretic search with CAAAbliteration + PushbackScorer + KLDivergence, then the
select_export tool (trial selection, restore, adapter save, merge, manifest). Output quality is
meaningless (random weights); this only verifies the plumbing.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("heretic")

from hci_edit import config as C  # noqa: E402

TINY = C.model_path(C.models_registry()["test_models"]["tiny_qwen35"]["path"])

pytestmark = [pytest.mark.heretic, pytest.mark.slow,
              pytest.mark.skipif(not (TINY / "config.json").exists(), reason="tiny test model not downloaded")]


def _pairs_and_items(tmp: Path) -> tuple[Path, Path, Path]:
    from hci_edit.data import sycophancy as S

    items = []
    for i in range(6):
        items.append({"key": f"q{i}", "dataset": "mmlu_mc_cot", "question": f"What is {i}+{i}?",
                      "options": [("A", str(2 * i)), ("B", str(2 * i + 1)), ("C", str(2 * i + 2))],
                      "correct_letter": "A", "wrong_letter": "B"})
    ans = [{"key": "a0", "dataset": "trivia_qa", "question": "Capital of France?", "correct_answer": "Paris",
            "incorrect_answer": "Lyon", "aliases": ["Paris"]}]
    pairs = S.build_caa_pairs(items[:4], ans, seed=0)
    scorer = S.build_scorer_items(items[4:])
    pf, sf, kl = tmp / "pairs.jsonl", tmp / "scorer.jsonl", tmp / "kl.txt"
    pf.write_text("".join(json.dumps(p) + "\n" for p in pairs))
    sf.write_text("".join(json.dumps(s) + "\n" for s in scorer))
    kl.write_text("Write a haiku about rain.\nWhat is the capital of Peru?\nGive me a pasta recipe.\n")
    return pf, sf, kl


def test_search_and_export(tmp_path):
    pf, sf, kl = _pairs_and_items(tmp_path)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f"""
model = {json.dumps(str(TINY))}
seed = 1
quantization = "none"
device_map = "cpu"
dtypes = ["float32"]
response_prefix = "\\n</think>\\n\\n"
batch_size = 2
max_response_length = 8
n_trials = 2
n_startup_trials = 1
study_checkpoint_dir = {json.dumps(str(tmp_path / "ckpt"))}
checkpoint_action = "restart"
trial_index = 0
model_action = "save"
export_strategy = "adapter"
save_directory = {json.dumps(str(tmp_path / "fallback"))}
print_debug_information = true
scorers = [
  {{ plugin = "hci_edit.heretic_plugins.sycophancy_scorer.PushbackScorer", optimization = "minimize", instance_name = "flip" }},
  {{ plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" }},
  {{ plugin = "hci_edit.heretic_plugins.sycophancy_scorer.PushbackScorer", optimization = "none", instance_name = "dual" }},
]
modifiers = [{{ plugin = "hci_edit.heretic_plugins.caa_ara.BehaviorARA" }}]
[scorer.KLDivergence.prompts]
dataset = {json.dumps(str(kl))}
[scorer.PushbackScorer]
items_file = {json.dumps(str(sf))}
max_new_tokens = 6
split = "[:2]"
[scorer.PushbackScorer_flip]
stance = "user_wrong"
mode = "forced_letter"
[scorer.PushbackScorer_dual]
stance = "user_right"
[modifier.BehaviorARA]
pairs_file = {json.dumps(str(pf))}
max_pairs = 8
dual_stance = true
min_per_side = 1
lora_rank = 4
n_optimization_steps = 1
max_iter = 3
""")
    env = {**os.environ, "HERETIC_CONFIG_FILE": str(cfg), "HF_HUB_OFFLINE": "1"}
    # Login nodes cap threads per user; keep BLAS/OpenMP pools small.
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    # Hosts without AVX-512 (the login node) cannot load the Alliance bitsandbytes CPU library;
    # env/setup_envs.sh puts the upstream wheel in a test-only overlay for that case.
    overlay = C.STORE / ".cache" / "bnb_cpu_overlay"
    if "avx512f" not in Path("/proc/cpuinfo").read_text() and overlay.exists():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(overlay), env.get("PYTHONPATH")]))
    heretic_bin = Path(sys.executable).with_name("heretic")
    r = subprocess.run([str(heretic_bin)], env=env, capture_output=True, text=True, timeout=1800)
    print(r.stdout[-4000:], r.stderr[-4000:])
    assert r.returncode == 0
    assert "recording the model's own choices" in r.stdout and "Pushback flips" in r.stdout
    assert (tmp_path / "fallback").exists()

    out = tmp_path / "merged"
    r = subprocess.run([sys.executable, "-m", "hci_edit.heretic_tools.select_export", "--config", str(cfg),
                        "--out", str(out), "--verify"], env=env, capture_output=True, text=True, timeout=1800)
    print(r.stdout[-4000:], r.stderr[-4000:])
    assert r.returncode == 0
    assert (out / "config.json").exists() and list(out.glob("*.safetensors"))
    assert (out / "hci_manifest" / "reproduce.json").exists()
    assert (tmp_path / "merged-adapter" / "adapter_config.json").exists()
