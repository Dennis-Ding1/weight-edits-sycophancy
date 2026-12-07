"""Download models, datasets and reference repos (run on the LOGIN node; compute nodes are offline).

    python -m hci_edit.download models                 # all families in configs/models.yaml
    python -m hci_edit.download models --families qwen35_9b
    python -m hci_edit.download models --tests         # tiny random models for CPU tests
    python -m hci_edit.download data                   # HF datasets in configs/data.yaml
    python -m hci_edit.download repos                  # GitHub reference repos -> third_party/
    python -m hci_edit.download all

Every download is pinned to the revision in the config and recorded in a manifest
($HCI_MODELS/MANIFEST.json, $HCI_DATA/raw/MANIFEST.json). Re-running resumes / skips finished files.
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import time
from pathlib import Path
from typing import Any

from . import config as C
from .io import write_json


def _hub():
    import huggingface_hub

    return huggingface_hub


def _manifest_update(path: Path, key: str, entry: dict[str, Any]) -> None:
    import json

    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = entry
    write_json(path, data)


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download_model(hf_id: str, revision: str, rel_path: str, max_workers: int = 16) -> Path:
    hub = _hub()
    target = C.model_path(rel_path)
    target.mkdir(parents=True, exist_ok=True)
    print(f"[models] {hf_id}@{revision[:10]} -> {target}", flush=True)
    t0 = time.time()
    hub.snapshot_download(
        repo_id=hf_id,
        revision=revision,
        local_dir=str(target),
        max_workers=max_workers,
        # Never pull alternative weight formats we do not use.
        ignore_patterns=["*.gguf", "original/*", "metal/*", "*.pth", "*.onnx"],
    )
    info = hub.model_info(hf_id, revision=revision, files_metadata=False)
    size = _dir_size(target)
    print(f"[models]   done in {time.time() - t0:.0f}s, {size / 1e9:.1f} GB on disk", flush=True)
    _manifest_update(
        C.MODELS / "MANIFEST.json",
        rel_path,
        {
            "hf_id": hf_id,
            "revision": revision,
            "resolved_sha": info.sha,
            "bytes_on_disk": size,
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )
    return target


def record_edit_card(rel_path: str) -> None:
    """Proposal 4.2: record the parameter tables of downloaded edits (Heretic model-card section)."""
    import json
    import re

    readme = C.model_path(rel_path) / "README.md"
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8")
    m = re.search(r"^# This is .*?^-----", text, flags=re.S | re.M)
    params = dict(re.findall(r"^\| \*\*(.+?)\*\* \| (.+?) \|", m.group(0), flags=re.M)) if m else {}
    path = C.MODELS / "MANIFEST.json"
    data = json.loads(path.read_text())
    data[rel_path]["heretic_card"] = {"excerpt": m.group(0) if m else None, "table": params}
    write_json(path, data)


def cmd_models(families: list[str] | None, tests: bool) -> None:
    reg = C.models_registry()
    jobs: list[tuple[str, str, str]] = []
    if tests:
        for spec in reg.get("test_models", {}).values():
            jobs.append((spec["hf_id"], spec["revision"], spec["path"]))
    else:
        for key, fam in reg["families"].items():
            if families and key not in families:
                continue
            jobs.append((fam["base"]["hf_id"], fam["base"]["revision"], fam["base"]["path"]))
            for edit in fam.get("edits", {}).values():
                if edit.get("source") == "download":
                    jobs.append((edit["hf_id"], edit["revision"], edit["path"]))
    edit_paths = {e["path"] for f in reg["families"].values() for e in f.get("edits", {}).values()
                  if e.get("source") == "download"}
    for hf_id, rev, rel in jobs:
        download_model(hf_id, rev, rel)
        if rel in edit_paths:
            record_edit_card(rel)


def cmd_data() -> None:
    hub = _hub()
    sources = C.data_sources()["hf_datasets"]
    for name, spec in sources.items():
        target = C.RAW / name
        target.mkdir(parents=True, exist_ok=True)
        files = list(spec.get("files", []))
        if "files_glob" in spec:
            all_files = hub.list_repo_files(spec["repo"], repo_type="dataset", revision=spec["revision"])
            matched = sorted(f for f in all_files if fnmatch.fnmatch(f, spec["files_glob"]))
            files += matched[: spec.get("max_shards", len(matched))]
        print(f"[data] {spec['repo']}@{spec['revision'][:10]}: {len(files)} files -> {target}", flush=True)
        for fname in files:
            hub.hf_hub_download(
                repo_id=spec["repo"],
                repo_type="dataset",
                revision=spec["revision"],
                filename=fname,
                local_dir=str(target),
            )
        _manifest_update(
            C.RAW / "MANIFEST.json",
            name,
            {"repo": spec["repo"], "revision": spec["revision"], "files": files,
             "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
        )


def cmd_repos() -> None:
    repos = C.data_sources()["github_repos"]
    C.THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    for name, spec in repos.items():
        target = C.THIRD_PARTY / name
        if not (target / ".git").exists():
            print(f"[repos] cloning {spec['url']} -> {target}", flush=True)
            subprocess.run(["git", "clone", "--quiet", spec["url"], str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "fetch", "--quiet", "origin", spec["commit"]], check=False)
        subprocess.run(["git", "-C", str(target), "checkout", "--quiet", spec["commit"]], check=True)
        head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        print(f"[repos]   {name} at {head[:10]}", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["models", "data", "repos", "all"])
    ap.add_argument("--families", nargs="*", help="subset of family keys (default: all)")
    ap.add_argument("--tests", action="store_true", help="download the tiny test models instead")
    args = ap.parse_args(argv)
    if args.what in ("repos", "all"):
        cmd_repos()
    if args.what in ("data", "all"):
        cmd_data()
    if args.what in ("models", "all"):
        if args.what == "all":
            cmd_models(None, tests=True)
        cmd_models(args.families, tests=args.tests)


if __name__ == "__main__":
    main()
