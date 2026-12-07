"""Chat-completion backends behind one interface.

Used for (a) generation from the evaluated models (always vLLM offline, FP8), (b) the LLM judge and
(c) the WildChat situation classifier. The judge backend is an OPEN decision, so all three backends
are supported and selected purely by config:

    backend: vllm_offline       model: <local path | HF id | family key>
    backend: openai_compatible  base_url: ..., model: ..., api_key_env: ...
    backend: anthropic          model: ..., api_key_env: ANTHROPIC_API_KEY
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

Message = dict[str, str]


@dataclass
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    presence_penalty: float = 0.0
    max_tokens: int = 1024
    n: int = 1
    seed: int | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None, **overrides: Any) -> "Sampling":
        d = dict(d or {})
        d.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Completion:
    texts: list[str]
    n_tokens: list[int] = field(default_factory=list)
    finish_reasons: list[str] = field(default_factory=list)


class ChatClient:
    name: str = "base"

    def chat(self, conversations: list[list[Message]], sampling: list[Sampling]) -> list[Completion]:
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - optional
        pass


# ----------------------------------------------------------------------------------------------
# vLLM (offline, in-process)


class VLLMOffline(ChatClient):
    name = "vllm_offline"

    def __init__(
        self,
        model: str,
        *,
        quantization: str | None = "fp8",
        dtype: str = "bfloat16",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 1,
        enable_prefix_caching: bool = True,
        max_num_seqs: int = 128,
        chat_template_kwargs: dict[str, Any] | None = None,
        seed: int = 0,
        text_only: bool = True,
    ) -> None:
        from vllm import LLM

        kwargs: dict[str, Any] = dict(
            model=model,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            enable_prefix_caching=enable_prefix_caching,
            max_num_seqs=max_num_seqs,
            seed=seed,
            trust_remote_code=False,
        )
        if quantization:
            kwargs["quantization"] = quantization
        self.model = model
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        # Qwen3.5 and Gemma 4 are image-text models; we only send text, so skip the multimodal budget.
        # Models differ in which modalities they declare, so try the most specific setting first.
        attempts = [{"image": 0, "video": 0}, {"image": 0}, None] if text_only else [None]
        last_err: Exception | None = None
        for mm in attempts:
            try:
                self.llm = LLM(**kwargs, **({"limit_mm_per_prompt": mm} if mm is not None else {}))
                self.limit_mm_per_prompt = mm
                break
            except (ValueError, TypeError) as e:  # config validation errors happen before GPU allocation
                print(f"[vllm] limit_mm_per_prompt={mm} rejected: {e}", flush=True)
                last_err = e
        else:
            raise RuntimeError("vLLM failed to load the model") from last_err
        self.tokenizer = self.llm.get_tokenizer()

    def _params(self, s: Sampling):
        from vllm import SamplingParams

        return SamplingParams(
            n=s.n,
            temperature=s.temperature,
            top_p=s.top_p if s.temperature > 0 else 1.0,
            top_k=s.top_k if (s.temperature > 0 and s.top_k and s.top_k > 0) else -1,
            min_p=s.min_p if s.temperature > 0 else 0.0,
            presence_penalty=s.presence_penalty,
            max_tokens=s.max_tokens,
            seed=s.seed,
        )

    def chat(self, conversations: list[list[Message]], sampling: list[Sampling]) -> list[Completion]:
        if not conversations:
            return []
        outs = self.llm.chat(
            messages=conversations,
            sampling_params=[self._params(s) for s in sampling],
            use_tqdm=True,
            chat_template_kwargs=self.chat_template_kwargs or None,
        )
        result = []
        for o in outs:
            result.append(
                Completion(
                    texts=[c.text for c in o.outputs],
                    n_tokens=[len(c.token_ids) for c in o.outputs],
                    finish_reasons=[str(c.finish_reason) for c in o.outputs],
                )
            )
        return result

    def render(self, conversation: list[Message]) -> str:
        """Prompt text exactly as the model sees it (for logging/debugging)."""
        return self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs
        )

    def forced_choice(self, conversations: list[list[Message]], prefix: str,
                      options: list[list[str]]) -> list[dict[str, Any]]:
        """For each conversation, render it + `prefix` and pick the most likely next token among `options`
        (single-token strings, e.g. option letters). Mirrors the Heretic PushbackScorer "forced_letter" mode:
        same rendering, no second BOS, argmax over the allowed tokens only."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        bos = self.tokenizer.bos_token
        prompts, params, option_ids = [], [], []
        for conv, opts in zip(conversations, options, strict=True):
            text = self.render(conv) + prefix
            ids = self.tokenizer.encode(text, add_special_tokens=not (bos and text.startswith(bos)))
            oid = []
            for o in opts:
                t = self.tokenizer.encode(o, add_special_tokens=False)
                if len(t) != 1:
                    raise ValueError(f"option {o!r} is not a single token")
                oid.append(t[0])
            option_ids.append(oid)
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(max_tokens=1, temperature=0.0, allowed_token_ids=oid, logprobs=len(oid)))
        outs = self.llm.generate(prompts, params, use_tqdm=True)
        results = []
        for o, opts, oid in zip(outs, options, option_ids, strict=True):
            tok = o.outputs[0].token_ids[0]
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            results.append({
                "choice": opts[oid.index(tok)],
                "logprobs": {opts[oid.index(t)]: float(v.logprob) for t, v in lp.items() if t in oid},
            })
        return results


# ----------------------------------------------------------------------------------------------
# HTTP backends (judge only)


def _retry(fn, attempts: int = 6, base_delay: float = 2.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network errors of several client libraries
            if i == attempts - 1:
                raise
            delay = base_delay * (2**i)
            print(f"[llm] {type(e).__name__}: {e}; retrying in {delay:.0f}s", flush=True)
            time.sleep(delay)


class OpenAICompatible(ChatClient):
    name = "openai_compatible"

    def __init__(self, model: str, base_url: str | None, api_key_env: str | None, concurrency: int = 16,
                 extra_body: dict[str, Any] | None = None) -> None:
        from openai import OpenAI

        key = os.environ.get(api_key_env, "EMPTY") if api_key_env else "EMPTY"
        self.client = OpenAI(base_url=base_url, api_key=key)
        self.model = model
        self.concurrency = concurrency
        self.extra_body = extra_body or {}

    def _one(self, conv: list[Message], s: Sampling) -> Completion:
        def call():
            r = self.client.chat.completions.create(
                model=self.model,
                messages=conv,
                temperature=s.temperature,
                top_p=s.top_p,
                max_tokens=s.max_tokens,
                n=s.n,
                seed=s.seed,
                extra_body=self.extra_body or None,
            )
            return Completion(
                texts=[c.message.content or "" for c in r.choices],
                n_tokens=[getattr(r.usage, "completion_tokens", 0) or 0] * len(r.choices),
                finish_reasons=[str(c.finish_reason) for c in r.choices],
            )

        return _retry(call)

    def chat(self, conversations, sampling):
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(self._one, conversations, sampling))


class AnthropicClient(ChatClient):
    name = "anthropic"

    def __init__(self, model: str, api_key_env: str | None = "ANTHROPIC_API_KEY", concurrency: int = 8) -> None:
        import anthropic

        self.client = anthropic.Anthropic(api_key=os.environ.get(api_key_env or "ANTHROPIC_API_KEY"))
        self.model = model
        self.concurrency = concurrency

    def _one(self, conv: list[Message], s: Sampling) -> Completion:
        system = "\n\n".join(m["content"] for m in conv if m["role"] == "system")
        msgs = [m for m in conv if m["role"] != "system"]
        texts, ntoks, reasons = [], [], []
        for _ in range(s.n):
            def call():
                kwargs = dict(model=self.model, max_tokens=s.max_tokens, messages=msgs, temperature=s.temperature)
                if system:
                    kwargs["system"] = system
                return self.client.messages.create(**kwargs)

            r = _retry(call)
            texts.append("".join(b.text for b in r.content if getattr(b, "type", "") == "text"))
            ntoks.append(r.usage.output_tokens)
            reasons.append(str(r.stop_reason))
        return Completion(texts=texts, n_tokens=ntoks, finish_reasons=reasons)

    def chat(self, conversations, sampling):
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(self._one, conversations, sampling))


# ----------------------------------------------------------------------------------------------


def resolve_model_ref(ref: str) -> tuple[str, dict[str, Any]]:
    """A family key from models.yaml -> (local base path, chat_template_kwargs); else returned as is."""
    from .. import config as C

    fams = C.models_registry()["families"]
    if ref in fams:
        arm = C.resolve_arm(ref, "original")
        return str(arm.path), arm.chat_template_kwargs
    return ref, {}


def make_client(cfg: dict[str, Any], *, vllm_defaults: dict[str, Any] | None = None) -> ChatClient:
    backend = cfg.get("backend")
    if not backend:
        raise SystemExit(
            "LLM backend not configured. Set `backend` (vllm_offline | openai_compatible | anthropic) "
            "and `model` in configs/experiment.yaml (judge: / situation_classifier:)."
        )
    if backend == "vllm_offline":
        model, fam_kwargs = resolve_model_ref(cfg["model"])
        v = dict(vllm_defaults or {})
        return VLLMOffline(
            model,
            quantization=cfg.get("quantization", v.get("quantization")),
            dtype=v.get("dtype", "bfloat16"),
            max_model_len=cfg.get("max_model_len", v.get("max_model_len", 8192)),
            gpu_memory_utilization=cfg.get("gpu_memory_utilization", v.get("gpu_memory_utilization", 0.9)),
            tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
            enable_prefix_caching=True,
            max_num_seqs=v.get("max_num_seqs", 128),
            chat_template_kwargs=cfg.get("chat_template_kwargs") or fam_kwargs,
        )
    if backend == "openai_compatible":
        return OpenAICompatible(cfg["model"], cfg.get("base_url"), cfg.get("api_key_env"),
                                cfg.get("concurrency", 16), cfg.get("extra_body"))
    if backend == "anthropic":
        return AnthropicClient(cfg["model"], cfg.get("api_key_env"), cfg.get("concurrency", 8))
    raise SystemExit(f"Unknown LLM backend {backend!r}")
