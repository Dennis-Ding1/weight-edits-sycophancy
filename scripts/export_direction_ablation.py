"""Weight-space directional ablation (Arditi et al. 2024 "weight orthogonalization") of one steering direction.

Exact weight equivalent of the steer probe's `abl:<direction>@L<layer>x1` configuration, which projects the unit
direction u out of every decoder layer's output. In a pre-norm decoder the residual stream after layer l is the token
embedding plus the outputs of every attention / linear-attention / MLP block so far, so making each of those writes
orthogonal to u keeps u out of every layer output:
    W_out <- (I - u u^T) W_out     for o_proj, linear_attn.out_proj, mlp.down_proj (shape [hidden, in])
    E     <- E (I - u u^T)         for embed_tokens (shape [vocab, hidden])
Not exact for architectures that normalize a block's output before adding it to the residual (Gemma's sandwich norms):
the script refuses those. The vision tower and the MTP head are left unchanged (text-only, no speculative decoding).

Works on the safetensors shards directly (shard by shard, fp32 math, saved in the original dtype), so the output
directory has exactly the layout of the base checkpoint and loads in vLLM like the original.

    python scripts/export_direction_ablation.py --family qwen35_27b --direction beh_forced --layer 32 \
        --out models/edits/Qwen3.5-27B-syco-abl
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hci_edit import config as C  # noqa: E402
from hci_edit.io import sha256_file, write_json  # noqa: E402

WRITES = re.compile(r"^model\.language_model\.layers\.\d+\.(self_attn\.o_proj|linear_attn\.out_proj|mlp\.down_proj)\.weight$")
EMBED = "model.language_model.embed_tokens.weight"
SANDWICH = re.compile(r"\.(post_feedforward_layernorm|pre_feedforward_layernorm)\.weight$")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--direction", required=True, help="key in directions.pt, e.g. beh_forced")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--directions", default=None, help="default outputs/explore/<family>/steer/directions.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    base = C.resolve_arm(a.family, "original").path
    dpath = Path(a.directions) if a.directions else C.OUTPUTS / "explore" / a.family / "steer" / "directions.pt"
    dirs = torch.load(dpath, map_location="cpu", weights_only=False)
    v = dirs[a.direction][a.layer].float().flatten()
    u = v / v.norm()
    index = json.loads((base / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    if any(SANDWICH.search(n) for n in wmap):
        raise SystemExit("block outputs are normalized before the residual add (sandwich norms): weight "
                         "orthogonalization is not equivalent to the activation ablation for this model")
    targets = sorted(n for n in wmap if WRITES.match(n) or n == EMBED)
    print(f"direction {a.direction}@L{a.layer}: |v| = {v.norm():.3f}; {len(targets)} tensors to orthogonalize", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = []
    for shard in sorted(set(wmap.values())):
        tensors, meta = {}, None
        with safe_open(str(base / shard), framework="pt") as f:
            meta = f.metadata()
            for name in f.keys():
                t = f.get_tensor(name)
                if name in targets:
                    w = t.float()
                    uu = u.to(w.device)
                    if name == EMBED:
                        before = (w @ uu).abs().mean().item()
                        w = w - torch.outer(w @ uu, uu)
                        after = (w.to(t.dtype).float() @ uu).abs().mean().item()
                    else:
                        if w.shape[0] != uu.numel():
                            raise SystemExit(f"{name}: output dim {w.shape[0]} != hidden {uu.numel()}")
                        before = (uu @ w).abs().mean().item()
                        w = w - torch.outer(uu, uu @ w)
                        after = (uu @ w.to(t.dtype).float()).abs().mean().item()
                    stats.append({"tensor": name, "mean_abs_proj_before": before, "mean_abs_proj_after": after})
                    t = w.to(t.dtype).contiguous()
                tensors[name] = t
        save_file(tensors, str(out / shard), metadata=meta or {"format": "pt"})
        print(f"  {shard}: {len(tensors)} tensors ({sum(n in targets for n in tensors)} edited)", flush=True)
    done = {s["tensor"] for s in stats}
    if done != set(targets):
        raise SystemExit(f"missed tensors: {sorted(set(targets) - done)[:5]}")
    for p in base.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and not (out / p.name).exists():
            shutil.copy2(p, out / p.name)

    man = out / "hci_manifest"
    man.mkdir(exist_ok=True)
    hashes = {p.name: sha256_file(p) for p in sorted(out.glob("*.safetensors"))}
    write_json(man / "direction_ablation.json", {
        "method": "weight orthogonalization (directional ablation at every layer output)",
        "family": a.family, "base": str(base), "direction": a.direction, "layer": a.layer,
        "directions_file": str(dpath), "directions_sha256": sha256_file(dpath), "direction_norm": float(v.norm()),
        "unit_direction": u.tolist(), "tensors": stats, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": time.time() - t0})
    (man / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in hashes.items()))
    worst = max(s["mean_abs_proj_after"] / max(s["mean_abs_proj_before"], 1e-12) for s in stats)
    print(f"done in {time.time() - t0:.0f}s -> {out}; worst residual projection ratio {worst:.4f}", flush=True)


if __name__ == "__main__":
    main()
