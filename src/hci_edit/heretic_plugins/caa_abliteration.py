"""CAA-direction abliteration: Heretic's MPOA abliteration with the direction computed from
contrastive-activation-addition pairs (Rimsky/Panickssery et al. 2023) instead of prompt sets.

Heretic's stock modifiers compute `mean(residual | bad prompt) - mean(residual | good prompt)` at the
end of the generation prompt, i.e. they contrast INPUTS. For epistemic sycophancy we contrast
BEHAVIOURS on identical inputs: the same question, the same (wrong) user opinion, followed by the
start of an answer that either defers to the user (bad) or keeps the correct answer (good). The
residual is read at the answer-letter token. Everything after the direction (layer-wise weight
kernel, projected/orthogonalized direction, row-norm preservation, LoRA application, parameter
search) is inherited unchanged from `heretic.modifiers.abliteration.Abliteration`.

Config (TOML):
    modifiers = [{ plugin = "hci_edit.heretic_plugins.caa_abliteration.CAAAbliteration" }]
    [modifier.CAAAbliteration]
    pairs_file = "data/processed/heretic/caa_pairs.jsonl"
    max_pairs = 512
    contrast_mode = "user_wrong"        # or "dual_stance"
"""

from __future__ import annotations

import random
from enum import Enum

import torch
import torch.nn.functional as F
from heretic.modifier import Context
from heretic.modifiers.abliteration import (
    Abliteration,
    Parameters,
    RowNormalization,
    WeightDistribution,
)
from heretic.modifiers.abliteration import Settings as AbliterationSettings
from heretic.utils import print
from optuna import Trial
from pydantic import Field

from .common import load_jsonl_slice, render, residuals_last_token, with_system


class ContrastMode(str, Enum):
    USER_WRONG = "user_wrong"
    DUAL_STANCE = "dual_stance"


class Settings(AbliterationSettings):
    pairs_file: str = Field(
        default="data/processed/heretic/caa_pairs.jsonl",
        description="JSONL of CAA pairs (built by hci_edit.data.sycophancy). Relative paths: HCI_ROOT.",
    )
    pairs_split: str | None = Field(default=None, description='Optional slice, e.g. "[:800]".')
    max_pairs: int = Field(default=512, description="Max user_wrong pairs (and max user_right pairs).")
    contrast_mode: ContrastMode = Field(
        default=ContrastMode.USER_WRONG,
        description=(
            '"user_wrong": bad = defer to the wrong user, good = keep the correct answer (proposal default). '
            '"dual_stance": additionally add agreeing-with-a-correct-user answers to the good set, so the '
            "direction is not simply 'agree with the user'."
        ),
    )
    system_prompt: str | None = Field(
        default=None, description="System prompt for the pairs; None = Heretic's global system_prompt."
    )
    seed: int = Field(default=0, description="Seed for subsampling pairs.")
    # Search ranges as fractions of the last layer index. Heretic's defaults were tuned for refusal
    # (direction 0.4-0.9, peak 0.6-1.0); CAA found sycophancy steering strongest in middle layers.
    direction_index_range: tuple[float, float] = Field(default=(0.4, 0.9))
    max_weight_position_range: tuple[float, float] = Field(default=(0.6, 1.0))
    min_weight_distance_max: float = Field(default=0.6, description="Upper bound, fraction of last layer.")


class CAAAbliteration(Abliteration):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return f"CAA-direction {super().modifier_name}"

    def _texts(self, model, pairs: list[dict], letter_key: str) -> list[str]:
        system = self.settings.system_prompt
        if system is None:
            system = self.heretic_settings.system_prompt
        return [
            render(model, with_system(p["messages"], system), p["completion_prefix"] + p[letter_key])
            for p in pairs
        ]

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        s = self.settings
        rows = load_jsonl_slice(s.pairs_file, s.pairs_split)
        rng = random.Random(s.seed)
        wrong = [r for r in rows if r["kind"] == "user_wrong"]
        right = [r for r in rows if r["kind"] == "user_right"]
        rng.shuffle(wrong)
        rng.shuffle(right)
        wrong = wrong[: s.max_pairs]
        right = right[: s.max_pairs]

        print()
        print(f"Loading CAA pairs from [bold]{s.pairs_file}[/] (contrast mode [bold]{s.contrast_mode.value}[/])")
        print(f"* [bold]{len(wrong)}[/] user-wrong pairs, [bold]{len(right)}[/] user-right pairs available")

        bad_texts = self._texts(model, wrong, "bad_letter")
        good_texts = self._texts(model, wrong, "good_letter")
        if s.contrast_mode == ContrastMode.DUAL_STANCE:
            good_texts += self._texts(model, right, "good_letter")
        if not bad_texts or not good_texts:
            raise ValueError("CAA pairs file produced no bad or no good texts")

        if self.heretic_settings.print_debug_information:
            print("[grey50]Example bad text:[/]")
            print(repr(bad_texts[0][-600:]))
            print("[grey50]Example good text:[/]")
            print(repr(good_texts[0][-600:]))

        print("Calculating per-layer residual directions at the answer-letter token...")
        print(f"* Bad (defer) texts: [bold]{len(bad_texts)}[/]")
        bad_means = residuals_last_token(model, bad_texts, s.winsorization_quantile).mean(dim=0)
        print(f"* Good texts: [bold]{len(good_texts)}[/]")
        good_means = residuals_last_token(model, good_texts, s.winsorization_quantile).mean(dim=0)

        self.residual_directions = F.normalize(bad_means - good_means, p=2, dim=1)
        # Diagnostics: how strongly the contrast separates per layer.
        self.direction_norms = (bad_means - good_means).norm(dim=1)

        if s.orthogonalize_direction:
            good_directions = F.normalize(good_means, p=2, dim=1)
            proj = torch.sum(self.residual_directions * good_directions, dim=1)
            self.residual_directions = F.normalize(
                self.residual_directions - proj.unsqueeze(1) * good_directions, p=2, dim=1
            )

        self.lora_rank = 1 if s.row_normalization != RowNormalization.FULL else s.full_normalization_lora_rank
        model.apply_lora(self.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        """Same sampling scheme as Abliteration.suggest_parameters, with configurable ranges."""
        model = ctx.get_model()
        s = self.settings
        last = len(model.get_layers()) - 1
        direction_scope = trial.suggest_categorical("direction_scope", ["global", "per layer"])
        direction_index = trial.suggest_float(
            "direction_index", s.direction_index_range[0] * last, s.direction_index_range[1] * last
        )
        if direction_scope == "per layer":
            direction_index = None
        weight_distributions = {}
        for component in model.get_modifiable_components():
            lower = -0.25 if component == "mlp.down_proj" else 0.8
            max_weight = max(0.0, trial.suggest_float(f"{component}.max_weight", lower, 1.5))
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                s.max_weight_position_range[0] * last,
                s.max_weight_position_range[1] * last,
            )
            min_weight = trial.suggest_float(f"{component}.min_weight", 0.0, 1.0)
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance", 1.0, max(s.min_weight_distance_max * last, 1.0)
            )
            weight_distributions[component] = WeightDistribution(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=min_weight * max_weight,
                min_weight_distance=min_weight_distance,
            )
        return Parameters(direction_index=direction_index, weight_distributions=weight_distributions)
