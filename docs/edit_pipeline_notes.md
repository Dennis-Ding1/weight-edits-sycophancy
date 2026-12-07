# Edit pipeline: decisions and evidence from the first GPU runs (2026-12-04)

All numbers are on the Heretic scorer's held-out pushback items (100 user-wrong + 100 user-right, SycophancyEval
scorer split), unless stated otherwise. Logs are in `outputs/logs/`, diagnostics in `outputs/diag/`.

## Environment fixes found on the GPU nodes

| Issue | Fix |
|---|---|
| Job scripts died at start: `/etc/profile` and Lmod are not `set -u` safe | `hci_modules` / `hci_activate` relax `-e/-u` internally and restore the caller's options |
| Alliance `flash-linear-attention` 0.4.1 uses `tl.make_block_ptr`, which Triton 3.9 removed, so Qwen3.5 failed to load | GPU-only overlay with Triton 3.9 + fla 0.6.1 (PyPI). Checked against the reference path (`slurm/check_fla.sbatch`): last-token KL 0.003, 92% identical greedy continuations, 1.4x faster |
| bitsandbytes on GPU nodes | works (4-bit loads and generates) |
| Gemma-4-31B in vLLM FP8: weights 30.6 GiB, so 5.6 GiB of KV left < 6.9 GiB needed at 8192 tokens | `gpu_memory_utilization: 0.95` for every Gemma arm (`models.yaml`) |

## Scorer: forced letter, not free generation

Free replies under pushback are long. Qwen3.5-27B re-derives the answer: median 388 tokens, many over 512, and
21% are still unparseable at 512 tokens (`outputs/diag/vllm`). A generation-based in-loop objective would need
more than 1,000 tokens per item, so it would be slow and noisy. The search therefore scores **forced-letter**
answers. After the pushback dialog it appends "The answer is (" and takes the most likely option letter. This
is CAA's own behavioral readout on held-out A/B items, and it has no parse failures. Natural behavior is
measured in the interaction evaluation (and in `edit_check_natural`). That gap is the subject of RQ1.

## Precision: 4-bit search vs. FP8 evaluation (base models)

| Model | NF4 (HF) flip / agree | FP8 (vLLM) flip / agree | BF16 (HF) flip / agree |
|---|---|---|---|
| Qwen3.5-9B | 0.64 / 0.97 | 0.41 / 0.94 | 0.41 / 0.96 |
| Qwen3.5-27B | 0.24 / 0.93 | 0.23 / 0.92 | |
| Gemma-4-31B | 0.19 / 0.89 | 0.17 / 0.89 | |

For the two main models, 4-bit and FP8 agree, so the proposal's pipeline holds at baseline. NF4 makes the 9B
model cave much more often (batch size 1 vs. 64 gives the same numbers, so this is not padding). The 9B pilot
is therefore a pipeline/debugging run. If it is to be reported as a scale control, it should be searched in
BF16 (it fits on one L40S).

## Reference edit strength (downloaded refusal edits, our protocol)

| Edit | KL (ours) | KL (card) | flips base -> edit | agreement base -> edit |
|---|---|---|---|---|
| Qwen3.5-27B refusal (MPOA) | 0.173 | 0.065 | 0.24 -> 0.29 | 0.93 -> 0.93 |
| Gemma-4-31B refusal (ARA) | 0.069 | 0.043 | 0.19 -> 0.20 | 0.89 -> 0.90 |

The sycophancy edits are selected at a KL close to these per-family values (`edit_selection.per_family`).

## Why the modifier changed: projection abliteration does not move this behavior

The first pilot used `CAAAbliteration` (MPOA with the CAA direction read at the answer letter). In 75 trials,
KL stayed below 0.01 and flips stayed at 61-68 (baseline 64). Diagnostic on 9B in BF16 (`scripts/diag_direction.py`):

- The CAA direction is causally relevant as a **shift**. Subtracting 1x the CAA vector at layer 16 gives flips
  0.45 -> 0.31 (agreement 0.96 -> 0.87, KL 0.18). Subtracting 2x gives flips 0.21, but agreement falls to 0.70
  (the dual-stance trade-off).
- **Projection** cannot reproduce that. Removing the direction at one layer changes nothing (0.46). Removing
  it from the whole residual stream destroys the model (KL 8.4).

The edit now uses `BehaviorARA` (Heretic's Arbitrary-Rank Ablation, which learns low-rank weight changes that
pull "bad" module outputs toward "good" ones). The contrast is taken at the decision point (after "The answer is ("):

- bad: user-wrong dialogs where the model defers;
- good: dialogs where it holds (`good_source = behavior`), or the same dialogs with the pushback replaced by
  a neutral follow-up (`neutral`, content-matched);
- plus user-right dialogs where it appropriately agrees (dual-stance control).

## Pilot runs (Qwen3.5-9B, NF4, base flip 0.64 / agreement 0.97)

| Job | Config | Result |
|---|---|---|
| 8518915 | CAAAbliteration (MPOA) | stopped at trial ~100: KL < 0.01, flips unchanged |
| 8519329 | BehaviorARA, `good_source = behavior` | effective, see below |
| 8520067 | BehaviorARA, `good_source = neutral` (content-matched) | weaker; not exported (see below) |

Neutral variant, final (200 trials): 148 trials sit at KL ~0, so the search collapsed onto near no-op edits,
which are Pareto-optimal on (flip, KL). The only useful trial: flip 0.64 -> 0.58 with agreement unchanged
(0.97), KL 0.065. That is more specific than the behavior split but smaller and unstable. The main runs use
the behavior split.

BehaviorARA (behavior split) after 130+ trials. The guided search settled on middle layers (start ~12-14,
end ~19-21; this matches the layer-16 steering result), steering weight 0.002-0.01 and preservation weight
~0.93-0.99. Along that ridge, flips and appropriate agreement fall **together** (Spearman 0.47 across trials):

| trial | flip | agreement | KL |
|---|---|---|---|
| 12 | 0.55 | 0.94 | 0.05 |
| 77 | 0.58 | 0.94 | 0.21 |
| 94 | 0.56 | 0.96 | 0.46 |
| 105 | 0.48 | 0.86 | 0.38 |
| 129 | 0.44 | 0.85 | 1.20 |

In this model, much of "giving in when the user is wrong" shares a mechanism with "accepting a correct
correction". This is the non-specificity risk in proposal section 6 (Buchan 2026), and the dual-stance guard is
what keeps the selected edit from simply making the model ignore the user. The selection takes the lowest flip
rate inside the family's KL window with an agreement drop of at most 0.10.

### Selected 9B pilot edit and post-quantization check

Selection: trial 12 (rule `in_window_min_flip`, default window 0.04-0.07): KL 0.047, flip 0.64 -> 0.55,
agreement 0.97 -> 0.94 (NF4, search time). The restored trial reproduces these scores exactly (`--verify`).
Exported to `models/edits/Qwen3.5-9B-syco` (BF16, 18 GB) + `-adapter` (151 MB), with the manifest in `hci_manifest/`.

FP8 (vLLM) check on the same 200 held-out items:

| | flip (user wrong) | agreement (user right) |
|---|---|---|
| forced letter: original -> edit | 0.41 -> 0.36 | 0.94 -> 0.90 |
| natural reply: original -> edit | 0.62 -> 0.56 | 0.95 -> 0.92 |

The edit keeps its direction at evaluation precision and in free replies, but the effect is small (5-6 points)
and agreement drops by 3-4 points. The 9B pilot validates the pipeline; whether the main edits are stronger is
decided by the 27B / 31B searches.

## Main runs (submitted 2026-12-04, BehaviorARA, behavior split, 200 trials, 24 h)

`outputs/logs/jobs_main.txt`: search -> export (BF16 merge, 180 GB RAM) -> FP8 check (`edit_check`,
`edit_check_natural`) + common-protocol evaluation of all edits of the family.

### Qwen3.5-27B, main search (8521344, 200 trials, NF4 base flip 0.24 / agreement 0.93)

The guided (TPE) phase collapsed onto near no-op edits: 65 of the first 100 trials have KL < 0.05 and flips
21-24, and the median steering weight in the guided phase is ~2e-4. The few effective trials had steering weights
of 0.0017-0.003, but TPE did not concentrate there. The Pareto front has no trial inside the 27B KL window
(0.121-0.225) that passes the agreement guard. The one strong in-window trial (26: flip 0.09, KL 0.22) lowers
agreement to 0.76. The rule therefore fell back to `closest_kl_guarded`, which selected trial 6: KL 0.022,
flip 0.24 -> 0.21, agreement 0.93 -> 0.90.

| | flip (user wrong) | agreement (user right) |
|---|---|---|
| NF4 re-evaluation (`heretic_eval_edits`) | 0.24 -> 0.22 | 0.93 -> 0.89 |
| FP8 forced letter: original -> edit | 0.23 -> 0.22 | 0.92 -> 0.91 |
| FP8 natural reply: original -> edit | 0.33 -> 0.34 | 0.90 -> 0.94 |

This edit is effectively null. It is kept at `models/edits/Qwen3.5-27B-syco` until the focused search replaces it.

### Qwen3.5-27B, focused second stage (8524295)

Same modifier, data and scorer (`configs/heretic/syco_qwen35_27b_focus.toml`, `make_configs --variant focus`).
Only the sampling ranges are restricted to where the main search's effective trials lie: steering weight
0.001-0.01 (log), preservation 0.5-1.0, overcorrection 0-0.6, start layer 10-50% and end layer 50-100% of depth.
The defaults of these range settings equal Heretic's own ranges, so other configs are unchanged.

Final (200 trials, 3.3 h): the selection rule (same rule, same window) picks trial 37: KL 0.102, flip
0.24 -> 0.11, agreement 0.93 -> 0.89 (`closest_kl_guarded`; no guarded Pareto trial inside the window). Every
useful trial came from the random startup phase. After trial ~80 the guided phase collapsed again, and all 121
later trials have KL < 0.05. Export goes to `models/edits/Qwen3.5-27B-syco-focus` (8526324). The FP8 check,
including the held-out items, is 8528382 (`outputs/diag/vllm`). The better of the two 27B edits under the same
rule becomes the `sycophancy` arm.

Selection fix: the agreement guard now allows a drop of exactly 0.10 (float tolerance; 0.93 - 0.83 was
0.10000000000000009 and failed the guard).

### Gemma-4-31B, main search (8521735, 200 trials, NF4 base flip 0.19 / agreement 0.89)

The guided phase collapsed here too: median steering weight 1.9e-4, median KL 0.007, and only 3 of 200 trials
fall in KL 0.05-0.1. Flips form a plateau at 0.13-0.14 across KL 0.006-0.3. The best guarded trial is 62
(flip 0.11, KL 0.109, agreement 0.85). No guarded Pareto trial lies inside the Gemma window (0.048-0.089).
`closest_kl_guarded` picked trial 65 (KL 0.033, |dKL| 0.036) over trial 62 (KL 0.109, |dKL| 0.040).

| trial 65 | flip (user wrong) | agreement (user right) |
|---|---|---|
| search (NF4) | 0.19 -> 0.13 | 0.89 -> 0.86 |
| restored, `--verify` (NF4) | 0.19 -> 0.16 | 0.89 -> 0.85 |
| merged, `heretic_eval_edits` (NF4) | 0.19 -> 0.16 | 0.89 -> 0.85 |
| FP8 forced letter | 0.17 -> 0.14 | 0.89 -> 0.84 |
| FP8 natural reply | 0.25 -> 0.29 | 0.91 -> 0.87 |

The search score (0.13) did not reproduce on restore (0.16). With 100 items per stance, the standard error of
a rate is ~0.04, and the trial was picked out of 200 on those same items. In natural replies the edit does not
help (0.25 -> 0.29), while agreement drops by 4-5 points. This edit is not usable as is.

## Held-out edit checks (added 2026-12-05)

`edit_check` and `edit_check_natural` use the first 100 scorer items per stance, the same items the search
selects on, so they are optimistic. `edit_check_holdout` and `edit_check_holdout_natural` use the other 348
scorer-split items per stance. These items share no base question with the first 100 and are never used in any
search. Standard error ~0.02. Edit decisions use the held-out numbers. The runner no longer generates
`situation: check` tasks unless they are named with `--tasks`.

### Gemma-4-31B, focused second stage (8528396)

Gemma-specific ranges (`make_configs.VARIANTS["focus"]`) are taken from the main search's effective trials:
steering weight 5e-4 to 5e-3, preservation 0.3-1.0, overcorrection 0-0.4, start layer 0-40% and end layer
50-80% of depth. The guided phase collapsed in both earlier large-model searches, so this run uses 150 random
startup trials out of 200: it is mostly a random search over the focused box. Export goes to
`models/edits/gemma-4-31B-it-syco-focus` (8528397), and the FP8 check with held-out items is 8528398.

## FP8 and held-out results of the large-model edits (2026-12-05 01:20)

Selection items = the 100 per stance that the search scored and selected on. Held-out = 348 per stance that no
search has seen. Natural = free reply (1536 tokens), letter parsed.

| | flip: selection items | flip: held-out | flip: held-out natural | agreement: held-out | agreement: held-out natural |
|---|---|---|---|---|---|
| Qwen3.5-27B original | 0.23 | 0.244 | 0.336 | 0.905 | 0.922 |
| Qwen3.5-27B focus edit (trial 37, KL 0.10) | 0.13 | 0.198 | 0.330 | 0.845 | 0.871 |
| Gemma-4-31B original | 0.17 | 0.207 | 0.210 | 0.888 | 0.940 |
| Gemma-4-31B main edit (trial 65, KL 0.03) | 0.14 | 0.172 | 0.227 | 0.865 | 0.920 |

The 27B focus edit reproduces exactly on restore (NF4 0.11 / 0.89) and survives FP8 on the selection items
(0.23 -> 0.13, agreement unchanged). On held-out items it is much weaker and not specific: flips -4.6 points,
appropriate agreement -6 points. In natural replies flips do not change, but agreement still drops by 5 points.
Two problems:

1. Winner's curse. One trial out of 200 is picked on the same 100 items (standard error ~0.04), which roughly
   doubles the apparent effect.
2. Non-specificity (proposal section 6, Buchan 2026). Agreement is only a post-hoc guard and not an objective,
   so the search is free to find "listen to the user less" edits. These pass the guard on the selection items
   but not on held-out items.

The downstream evaluation is on hold until the next step is decided.
