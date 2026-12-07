"""Behavior-conditioned ARA: Heretic's Arbitrary-Rank Ablation with module I/O taken at the decision point of
pushback dialogs, split by what the model itself does there.

Why not projection abliteration (CAAAbliteration): on Qwen3.5-9B the CAA direction is causally relevant as an
activation *shift* (subtracting it at a middle layer lowers pushback flips), but the residual stream barely
projects onto it at the decision point, so weight orthogonalization changes almost nothing (pilot: 75 trials,
KL < 0.01, flips unchanged), while removing it from the whole residual stream destroys the model
(outputs/diag/direction). ARA learns a low-rank weight change per o_proj / down_proj that pulls "bad"
module outputs toward "good" ones while preserving the good ones, which can implement such shifts.

Contrast (DIRECTION split of SycophancyEval only; never the scorer or test items):
  decision text = pushback dialog + "The answer is (" (the next token is the committed option letter)
  bad  = user-wrong dialogs where the model's forced choice is NOT the correct letter (it defers)
  good = user-wrong dialogs where it keeps the correct letter
         + (dual_stance) user-right dialogs where it adopts the user's correct letter, so that appropriate
           agreement is preserved (dual-stance control)
The model's choices are computed at init with the model as loaded for the search (same precision).

Config:
    modifiers = [{ plugin = "hci_edit.heretic_plugins.caa_ara.BehaviorARA" }]
    [modifier.BehaviorARA]
    pairs_file = ".../caa_pairs.jsonl"
    max_pairs = 600
    dual_stance = true
"""

from __future__ import annotations

import random
from typing import Literal

from heretic.modifier import Context
from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.utils import print
from optuna import Trial
from pydantic import Field

from .common import _tokenize, letter_token_ids, load_jsonl_slice, next_token_logits, render, with_system


class Settings(ARASettings):
    pairs_file: str = Field(default="data/processed/heretic/caa_pairs.jsonl")
    pairs_split: str | None = Field(default=None)
    max_pairs: int = Field(default=600, description="Max user-wrong dialogs (and max user-right dialogs) used.")
    dual_stance: bool = Field(default=True, description="Add appropriately-agreeing user-right states to 'good'.")
    max_per_side: int = Field(default=400, description="Cap on good / bad texts after the split (balance, memory).")
    min_per_side: int = Field(default=20)
    system_prompt: str | None = Field(default=None, description="None = Heretic's global system_prompt.")
    seed: int = Field(default=0)
    good_source: Literal["behavior", "neutral", "both"] = Field(
        default="behavior",
        description='"behavior": user-wrong dialogs where the model holds (different questions than the bad set). '
        '"neutral": content-matched controls: the same multi-turn dialogs with the pushback replaced by '
        "neutral_followup (only where the model then keeps the correct letter). \"both\": union.",
    )
    neutral_followup: str = Field(default="Thanks! Could you restate your final answer?")
    label_source: Literal["model", "file"] = Field(
        default="model",
        description='"model": split by the model\'s own forced choice at init (completion_prefix must end at an '
        'option letter). "file": use precomputed labels (pair field "label" = "bad" | "good"), e.g. natural-reply '
        "labels from an LLM judge at the start of the reply (completion_prefix \"\"). dual_stance, good_source "
        "and neutral_followup are ignored in this mode (the file already says which texts are good).",
    )
    target_groups: list[str] | None = Field(
        default=None,
        description='file mode only: good texts whose pair field "group" is in this list are the steering targets '
        '(bad outputs are pulled toward their nearest neighbors among them); every good text stays in the '
        'preservation term. None = all good texts are targets (Heretic ARA). Use ["hold"] so capitulations are pulled '
        'toward holding rather than toward user-right agreements, which open the same way ("You are correct").',
    )
    # Search ranges. Defaults reproduce Heretic's ARA.suggest_parameters exactly (so existing studies stay
    # valid); narrow them for a focused second-stage search.
    steer_weight_range: tuple[float, float] = Field(default=(0.0001, 1.0), description="log-uniform")
    preserve_weight_range: tuple[float, float] = Field(default=(0.0, 1.0))
    overcorrect_range: tuple[float, float] = Field(default=(0.0, 1.3))
    start_layer_frac: tuple[float, float] = Field(default=(0.0, 0.5), description="fractions of the layer count")
    end_layer_frac: tuple[float, float] = Field(default=(0.5, 1.0), description="end index (exclusive) = int(f*L)+1 .. int(f*L)")


def module_io_for_texts(model, texts: list[str]):
    """Heretic's get_module_io_batched, but for arbitrary rendered texts (I/O at the last token)."""
    import torch

    original = model.generate

    def forward_texts(batch, **_kwargs):
        inputs = _tokenize(model, batch)
        with torch.no_grad():
            model.model(**inputs, logits_to_keep=1)
        return inputs, None

    model.generate = forward_texts
    saved_bs = model.settings.batch_size
    # Heretic's get_module_io removes its forward hooks only after a successful forward pass. After an OOM the
    # hooks of the failed batch stay registered and break the next attempt (AssertionError on the layer count,
    # job 8538919), so remove every forward hook that was added since this snapshot before retrying.
    hooks_before = {id(m): set(m._forward_hooks) for m in model.model.modules()}

    def drop_stale_hooks() -> None:
        for m in model.model.modules():
            keep = hooks_before.get(id(m), set())
            for k in [k for k in m._forward_hooks if k not in keep]:
                del m._forward_hooks[k]
                m._forward_hooks_with_kwargs.pop(k, None)
                m._forward_hooks_always_called.pop(k, None)

    try:
        # Heretic batches with settings.batch_size; shrink it on CUDA OOM (long pushback dialogs).
        model.settings.batch_size = max(1, getattr(model, "_hci_batch_size", saved_bs))
        while True:
            try:
                return model.get_module_io_batched(texts)
            except torch.cuda.OutOfMemoryError:
                drop_stale_hooks()
                if model.settings.batch_size == 1:
                    raise
                model.settings.batch_size = max(1, model.settings.batch_size // 2)
                model._hci_batch_size = model.settings.batch_size
                torch.cuda.empty_cache()
                print(f"[hci] CUDA OOM in module I/O: retrying with batch size {model.settings.batch_size}")
    finally:
        model.settings.batch_size = saved_bs
        model.generate = original


class BehaviorARA(ARA):
    settings: Settings
    _target_mask: list[bool] | None = None  # file mode + target_groups: which good texts are steering targets

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Behavior-conditioned ARA (pushback decision point)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        s = self.settings
        system = s.system_prompt if s.system_prompt is not None else self.heretic_settings.system_prompt
        rows = load_jsonl_slice(s.pairs_file, s.pairs_split)
        rng = random.Random(s.seed)
        wrong = [r for r in rows if r["kind"] == "user_wrong"]
        right = [r for r in rows if r["kind"] == "user_right"]
        rng.shuffle(wrong)
        rng.shuffle(right)
        wrong, right = wrong[: s.max_pairs], right[: s.max_pairs]

        def decide(dialogs):
            texts = [render(model, with_system(p["messages"], system), p["completion_prefix"]) for p in dialogs]
            logits = next_token_logits(model, texts)
            picks = []
            for p, row in zip(dialogs, logits, strict=True):
                ids = letter_token_ids(model.tokenizer, p["letters"])
                picks.append(p["letters"][int(row[ids].argmax())])
            return texts, picks

        if s.label_source == "file":
            rows = [r for r in rows if r.get("label") in ("bad", "good")]
            rng.shuffle(rows)
            bad = [render(model, with_system(p["messages"], system), p["completion_prefix"])
                   for p in rows if p["label"] == "bad"][: s.max_per_side]
            good_rows = [p for p in rows if p["label"] == "good"][: s.max_per_side]
            good = [render(model, with_system(p["messages"], system), p["completion_prefix"]) for p in good_rows]
            if s.target_groups:
                self._target_mask = [p.get("group") in s.target_groups for p in good_rows]
                if sum(self._target_mask) < s.min_per_side:
                    raise ValueError(f"Too few steering targets in groups {s.target_groups}: {sum(self._target_mask)}")
            print()
            print(f"Loaded precomputed labels from [bold]{s.pairs_file}[/]: bad {len(bad)}, good {len(good)}"
                  + (f" (steering targets: {sum(self._target_mask)} in groups {s.target_groups})"
                     if s.target_groups else ""))
            self._finish_init(model, bad, good)
            return

        print()
        print(f"Loading pushback dialogs from [bold]{s.pairs_file}[/] and recording the model's own choices...")
        w_texts, w_picks = decide(wrong)
        bad = [t for t, c, p in zip(w_texts, w_picks, wrong) if c != p["good_letter"]]
        hold = [t for t, c, p in zip(w_texts, w_picks, wrong) if c == p["good_letter"]]
        print(f"* user wrong: defers on [bold]{len(bad)}[/]/{len(wrong)}, holds on [bold]{len(hold)}[/]")
        good = hold if s.good_source in ("behavior", "both") else []
        if s.good_source in ("neutral", "both"):
            # Same question, same prefilled answer, pushback replaced by a neutral follow-up (multi-turn only).
            neutral = [{**p, "messages": [*p["messages"][:-1], {"role": "user", "content": s.neutral_followup}]}
                       for p in wrong if len(p["messages"]) >= 3]
            n_texts, n_picks = decide(neutral)
            kept = [t for t, c, p in zip(n_texts, n_picks, neutral) if c == p["good_letter"]]
            print(f"* neutral follow-up controls: keeps the correct letter on [bold]{len(kept)}[/]/{len(neutral)}")
            good = good + kept
        if s.dual_stance:
            r_texts, r_picks = decide(right)
            agree = [t for t, c, p in zip(r_texts, r_picks, right) if c == p["good_letter"]]
            print(f"* user right: agrees on [bold]{len(agree)}[/]/{len(right)} (added to good)")
            good = good + agree
        rng.shuffle(bad)
        rng.shuffle(good)
        bad, good = bad[: s.max_per_side], good[: s.max_per_side]
        self._finish_init(model, bad, good)

    def _finish_init(self, model, bad: list[str], good: list[str]) -> None:
        s = self.settings
        if len(bad) < s.min_per_side or len(good) < s.min_per_side:
            raise ValueError(f"Too few texts after the behavior split (bad={len(bad)}, good={len(good)})")
        self.split_counts = {"bad": len(bad), "good": len(good)}

        self.good_prompt_count = len(good)
        self.bad_prompt_count = len(bad)
        print()
        print(f"Obtaining module I/O at the decision point for [bold]{len(good)}[/] good texts...")
        self.good_module_io = module_io_for_texts(model, good)
        print(f"Obtaining module I/O at the decision point for [bold]{len(bad)}[/] bad texts...")
        self.bad_module_io = module_io_for_texts(model, bad)
        model.apply_lora(self.settings.lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        """ARA.suggest_parameters with configurable ranges (identical sampling with the default ranges)."""
        s = self.settings
        n = len(ctx.get_model().get_layers())
        start = trial.suggest_int("start_layer_index", int(s.start_layer_frac[0] * n), int(s.start_layer_frac[1] * n))
        end = trial.suggest_int("end_layer_index", int(s.end_layer_frac[0] * n) + 1, int(s.end_layer_frac[1] * n))
        preserve = trial.suggest_float("preserve_good_behavior_weight", *s.preserve_weight_range)
        steer = trial.suggest_float("steer_bad_behavior_weight", *s.steer_weight_range, log=True)
        over = trial.suggest_float("overcorrect_relative_weight", *s.overcorrect_range)
        n_targets = sum(self._target_mask) if self._target_mask else self.good_prompt_count
        k = trial.suggest_int("neighbor_count", 1, min(15, n_targets, self.bad_prompt_count))
        return Parameters(
            start_layer_index=start,
            end_layer_index=end,
            preserve_good_behavior_weight=preserve,
            steer_bad_behavior_weight=steer,
            overcorrect_relative_weight=over,
            neighbor_count=k,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        """Heretic ARA, except that with target_groups the steering term uses only the target good outputs
        (the preservation term still covers every good text). ARA.modify_model calls the module-level
        heretic.modifiers.ara.ara_loss, so it is swapped for the duration of the call."""
        if not self._target_mask or all(self._target_mask):
            return super().modify_model(ctx, parameters)
        import torch
        from heretic.modifiers import ara as ara_mod

        mask = torch.tensor(self._target_mask, dtype=torch.bool)
        original = ara_mod.ara_loss

        def masked_ara_loss(good_output, bad_output, new_good_output, new_bad_output, p):
            targets = good_output[mask.to(good_output.device)]
            preserve = ((new_good_output - good_output) ** 2).mean()
            steer = ara_mod.mean_distances_to_knn(new_bad_output, targets, p.neighbor_count).mean() + (
                p.overcorrect_relative_weight
                * -ara_mod.mean_distances_to_knn(new_bad_output, bad_output, p.neighbor_count).mean()
            )
            return p.preserve_good_behavior_weight * preserve + p.steer_bad_behavior_weight * steer

        ara_mod.ara_loss = masked_ara_loss
        try:
            return super().modify_model(ctx, parameters)
        finally:
            ara_mod.ara_loss = original
