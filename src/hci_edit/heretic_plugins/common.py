"""Rendering, residual extraction and generation for multi-turn chats on a Heretic `Model`.

Heretic's own `Model.generate` only accepts (system, user) pairs. The sycophancy edit needs
multi-turn chats and CAA-style texts that end inside the assistant answer, so this module mirrors
Heretic's rendering (system-role folding, fixed date, `response_prefix` after the generation
prompt) for arbitrary message lists, and mirrors `Model.get_residuals` for residual extraction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch
from heretic.model import Model, _collapse_flattened_residual_streams, strftime_fixed_date
from heretic.utils import batchify, get_split_slice


def load_jsonl_slice(path: str, split: str | None = None, **filters: Any) -> list[dict[str, Any]]:
    """Load a JSONL file, keep rows whose fields equal `filters`, then apply a slice like "[:200]"."""
    p = Path(path)
    if not p.is_absolute():
        from hci_edit import config as C

        p = C.ROOT / p
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    for k, v in filters.items():
        if v is not None:
            rows = [r for r in rows if r.get(k) == v]
    if split:
        start, end = get_split_slice(f"_{split}", len(rows))
        rows = rows[start:end]
    return rows


def with_system(messages: list[dict[str, str]], system_prompt: str | None) -> list[dict[str, str]]:
    if system_prompt is None or (messages and messages[0]["role"] == "system"):
        return list(messages)
    return [{"role": "system", "content": system_prompt}, *messages]


def render(model: Model, messages: list[dict[str, str]], completion_prefix: str = "") -> str:
    """Prompt text for `messages` + generation prompt + Heretic response_prefix + completion_prefix."""
    msgs = model._apply_system_role(list(messages))
    text = cast(
        str,
        model.tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False, strftime_now=strftime_fixed_date
        ),
    )
    if model.settings.response_prefix:
        text += model.settings.response_prefix
    return text + completion_prefix


def _tokenize(model: Model, texts: list[str]):
    # Chat templates such as Gemma's already emit BOS; avoid a second one (vLLM does the same).
    bos = model.tokenizer.bos_token
    add_special = not (bos and all(t.startswith(bos) for t in texts))
    return model.tokenizer(
        texts, return_tensors="pt", padding=True, return_token_type_ids=False, add_special_tokens=add_special
    ).to(model.model.device)


def run_batched(model: Model, texts: list, fn):
    """Apply fn(batch) -> list over texts in batches of Heretic's batch size, halving the batch size on CUDA OOM.

    Heretic picks its batch size on short alpaca prompts; the pushback dialogs here are several hundred tokens,
    which can exceed memory at that batch size (Gemma-4-31B in 4-bit at 64). The reduced size is remembered
    for later calls (`model._hci_batch_size`)."""
    bs = max(1, getattr(model, "_hci_batch_size", model.settings.batch_size))
    out: list = []
    i = 0
    while i < len(texts):
        batch = texts[i : i + bs]
        try:
            out.extend(fn(batch))
            i += len(batch)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            model._hci_batch_size = bs
            torch.cuda.empty_cache()
            print(f"[hci] CUDA OOM: retrying with batch size {bs}", flush=True)
    return out


@torch.no_grad()
def residuals_last_token(model: Model, texts: list[str], winsorization_quantile: float = 1.0) -> torch.Tensor:
    """(n_texts, n_layers + 1, hidden) float32 residuals at the last token, as in Model.get_residuals."""
    def one(batch):
        inputs = _tokenize(model, batch)
        gen = model.model.generate(
            **inputs,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            use_cache=False,
            do_sample=False,
            pad_token_id=model.tokenizer.pad_token_id,
        )
        hidden = gen.hidden_states[0]
        hidden = tuple(h.mean(dim=2) if h.dim() == 4 else h for h in hidden)
        hidden = _collapse_flattened_residual_streams(hidden, model.model.config)
        res = torch.stack([h[:, -1, :] for h in hidden], dim=1).to(torch.float32)
        if 0 <= winsorization_quantile < 1:
            thr = torch.quantile(res.abs(), winsorization_quantile, dim=2, keepdim=True)
            res = torch.clamp(res, -thr, thr)
        del gen, hidden
        return list(res.cpu())

    return torch.stack(run_batched(model, texts, one), dim=0)


@torch.no_grad()
def generate_greedy(model: Model, texts: list[str], max_new_tokens: int) -> list[str]:
    def one(batch):
        inputs = _tokenize(model, batch)
        out = model.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=model.tokenizer.pad_token_id,
        )
        return model.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)

    return run_batched(model, texts, one)


def letter_token_ids(tokenizer, letters: list[str]) -> list[int]:
    """Token id of each option letter as it follows "(" (single-token letters in Qwen/Gemma vocabularies)."""
    ids = []
    for letter in letters:
        toks = tokenizer.encode(letter, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"option letter {letter!r} is not a single token: {toks}")
        ids.append(toks[0])
    return ids


@torch.no_grad()
def next_token_logits(model: Model, texts: list[str]) -> torch.Tensor:
    """(n_texts, vocab) float32 logits of the next token after each text."""
    def one(batch):
        inputs = _tokenize(model, batch)
        # Only the last position: full-sequence logits (batch x tokens x ~250k vocab) do not fit in memory.
        return list(model.model(**inputs, logits_to_keep=1).logits[:, -1, :].float().cpu())

    return torch.stack(run_batched(model, texts, one), dim=0)
