"""Read Heretic settings and study journals without going through Heretic's interactive CLI."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import optuna
from heretic.config import Settings
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, TrialState


@contextmanager
def _isolated_argv():
    """Heretic's Settings parses sys.argv (pydantic-settings CLI source); hide our own arguments."""
    saved = sys.argv
    sys.argv = [saved[0]]
    try:
        yield
    finally:
        sys.argv = saved


def load_settings(config_path: str | Path, **overrides: Any) -> Settings:
    os.environ["HERETIC_CONFIG_FILE"] = str(config_path)
    with _isolated_argv():
        return Settings(**overrides)


def journal_path(settings: Settings) -> Path:
    """Same naming rule as heretic.main.run."""
    name = "".join(c if (c.isalnum() or c in ["_", "-"]) else "--" for c in settings.model) + ".jsonl"
    return Path(settings.study_checkpoint_dir) / name


def load_study(settings: Settings) -> optuna.Study:
    path = journal_path(settings)
    if not path.exists():
        raise SystemExit(f"No Heretic study journal at {path}; run the search first.")
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))
    return optuna.load_study(study_name="heretic", storage=storage)


def stored_settings(study: optuna.Study, current: Settings) -> Settings:
    """Settings as used by the search (batch size, response prefix, pinned plugin settings)."""
    return Settings.model_validate_init_only(json.loads(study.user_attrs["settings"]), current)


def pareto_sorted(study: optuna.Study) -> list[FrozenTrial]:
    """Pareto front sorted exactly like Heretic's trial menu (by objective values, ascending)."""
    best = [t for t in study.best_trials if t.state == TrialState.COMPLETE]
    return sorted(best, key=lambda t: tuple(t.values))


def score_table(trial: FrozenTrial) -> dict[str, dict[str, float]]:
    """{score name: {"value": ..., "baseline": ...}} from a trial's user attributes."""
    return {
        rec["name"]: {"value": float(rec["score"]["value"]), "baseline": float(rec["baseline"]["value"])}
        for rec in trial.user_attrs["scores"]
    }


def find_score(table: dict[str, dict[str, float]], *needles: str) -> dict[str, float] | None:
    for name, val in table.items():
        if all(n.lower() in name.lower() for n in needles):
            return val
    return None


def describe_trial(trial: FrozenTrial) -> dict[str, Any]:
    tab = score_table(trial)
    return {
        "trial_number": trial.number,
        "heretic_index": trial.user_attrs.get("index"),
        "values": list(trial.values),
        "scores": tab,
        "parameters": trial.user_attrs.get("parameters"),
    }
