"""Load the YAML configs and resolve storage paths (see configs/paths.sh)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("HCI_ROOT", Path(__file__).resolve().parents[2]))
STORE = Path(os.environ.get("HCI_STORE", ROOT))
MODELS = Path(os.environ.get("HCI_MODELS", STORE / "models"))
DATA = Path(os.environ.get("HCI_DATA", STORE / "data"))
OUTPUTS = Path(os.environ.get("HCI_OUTPUTS", STORE / "outputs"))
THIRD_PARTY = Path(os.environ.get("HCI_THIRD_PARTY", ROOT / "third_party"))
CONFIGS = ROOT / "configs"

RAW = DATA / "raw"
PROCESSED = DATA / "processed"
EVAL_ITEMS = PROCESSED / "eval"
HERETIC_DATA = PROCESSED / "heretic"


def load_yaml(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def experiment() -> dict[str, Any]:
    return load_yaml(CONFIGS / "experiment.yaml")


@lru_cache(maxsize=None)
def models_registry() -> dict[str, Any]:
    return load_yaml(CONFIGS / "models.yaml")


@lru_cache(maxsize=None)
def data_sources() -> dict[str, Any]:
    return load_yaml(CONFIGS / "data.yaml")


@lru_cache(maxsize=None)
def system_prompts() -> dict[str, str | None]:
    return load_yaml(CONFIGS / "system_prompts.yaml")


def model_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else MODELS / p


@dataclass(frozen=True)
class Arm:
    """One model variant of a family: 'original' or an edit key such as 'refusal'."""

    family: str
    arm: str
    path: Path
    chat_template_kwargs: dict[str, Any]
    sampling: dict[str, Any]

    @property
    def name(self) -> str:
        return f"{self.family}/{self.arm}"


def family(family_key: str) -> dict[str, Any]:
    fams = models_registry()["families"]
    if family_key not in fams:
        raise KeyError(f"Unknown family {family_key!r}; known: {sorted(fams)}")
    return fams[family_key]


def resolve_arm(family_key: str, arm: str) -> Arm:
    fam = family(family_key)
    if arm == "original":
        rel = fam["base"]["path"]
    else:
        edits = fam.get("edits", {})
        if arm not in edits:
            raise KeyError(f"Family {family_key} has no edit {arm!r}; known: {sorted(edits)}")
        rel = edits[arm]["path"]
    return Arm(
        family=family_key,
        arm=arm,
        path=model_path(rel),
        chat_template_kwargs=dict(fam.get("thinking_off", {}).get("chat_template_kwargs", {})),
        sampling=dict(fam.get("sampling", {})),
    )


def cells_for_family(family_key: str) -> list[tuple[str, str]]:
    """(arm, condition) cells of the 2x2 designs that involve this family.

    For every behavior: original x {none, prompt}, edit x {none, prompt}.
    """
    exp = experiment()
    cells: list[tuple[str, str]] = []
    for beh in exp["behaviors"].values():
        if family_key not in beh["families"]:
            continue
        for arm in ("original", beh.get("edit_per_family", {}).get(family_key, beh["edit"])):
            for cond in ("none", beh["prompt_condition"]):
                if (arm, cond) not in cells:
                    cells.append((arm, cond))
    return cells
