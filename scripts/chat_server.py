"""Serve one arm (original or an edit) with vLLM's OpenAI-compatible server, for interactive chat.

Runs on a GPU node (see slurm/chat_server.sbatch). Uses the same model path, FP8 settings and thinking-off
chat template as the main runs, and registers itself in $HCI_OUTPUTS/chat_servers/<job>.json so that
scripts/chat_ui.py (login node) can find it. The registry file holds a random API key; the directory is
private to the user.

    python scripts/chat_server.py --family qwen35_27b --arm sycophancy_knownhold
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from hci_edit import config as C


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, help="e.g. qwen35_27b, gemma4_31b, qwen35_9b")
    ap.add_argument("--arm", required=True, help="original, or an edit key from configs/models.yaml")
    ap.add_argument("--max-model-len", type=int, default=None)
    args = ap.parse_args()

    exp = C.experiment()
    fam = C.family(args.family)
    arm = C.resolve_arm(args.family, args.arm)
    if not Path(arm.path).is_dir():
        sys.exit(f"[chat_server] weights not found: {arm.path} (merged weights of some edits were deleted; "
                 f"see configs/models.yaml)")
    v = {**exp["vllm"], **fam.get("vllm", {})}

    port = free_port()
    host = socket.getfqdn()
    api_key = secrets.token_urlsafe(24)
    name = f"{fam['display']} | {args.arm}"
    job = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")

    reg_dir = Path(os.environ["HCI_OUTPUTS"]) / "chat_servers"
    reg_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(reg_dir, 0o700)
    reg = reg_dir / f"{job}.json"

    cmd = [
        "vllm", "serve", str(arm.path),
        "--served-model-name", name,
        "--host", "0.0.0.0", "--port", str(port),
        "--api-key", api_key,
        "--dtype", v["dtype"],
        "--max-model-len", str(args.max_model_len or v["max_model_len"]),
        "--gpu-memory-utilization", str(v["gpu_memory_utilization"]),
        "--max-num-seqs", "16",
        "--language-model-only",
        "--default-chat-template-kwargs", json.dumps(arm.chat_template_kwargs),
        "--generation-config", "vllm",   # sampling comes from the request (family settings), not the model files
    ]
    if v.get("quantization"):
        cmd += ["--quantization", v["quantization"]]
    if v.get("enable_prefix_caching"):
        cmd += ["--enable-prefix-caching"]

    entry = {
        "job": job, "name": name, "family": args.family, "arm": args.arm, "model_path": str(arm.path),
        "host": host, "port": port, "api_key": api_key, "sampling": arm.sampling,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    fd = os.open(reg, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(entry, f, indent=2)
    print(f"[chat_server] {name} -> http://{host}:{port}/v1 (registry {reg})", flush=True)

    proc = subprocess.Popen(cmd)

    def stop(signum, _frame):
        proc.send_signal(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        rc = proc.wait()
    finally:
        reg.unlink(missing_ok=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
