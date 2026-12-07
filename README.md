# Parameter-level behavior edits vs. prompting: interaction-level evaluation

Code for the project described in [proposal_en.md](proposal_en.md). Two ~30B model families
(Qwen3.5-27B, Gemma-4-31B-it) and a 9B pilot (Qwen3.5-9B). One behavior is edited at a time
(refusal: downloaded Heretic edits; epistemic sycophancy: our own Heretic edit). Each edit is
compared with a system prompt in a 2x2 design and measured on interaction qualities across
interaction situations.

Cluster: Killarney (Alliance), 1x L40S (48 GB) + 128 GB RAM per job, account `aip-agoldenb`.
The login node has internet; **compute nodes are treated as offline** (all jobs set `HF_HUB_OFFLINE=1`).

## Status

State on 2026-12-04:

| Part | State |
|---|---|
| Environments | built: `envs/heretic` (py3.12, heretic 2.1.0, torch 2.13, transformers 5.24), `envs/eval` (py3.14, vLLM 0.32.0, torch 2.13, transformers 5.19) |
| Models | downloaded at pinned revisions, about 255 GB: Qwen3.5-9B/27B, Gemma-4-31B-it, two coder3101 refusal edits (`models/MANIFEST.json`, incl. their Heretic parameter tables) |
| Data | downloaded to `data/raw/` (SycophancyEval, harmless_alpaca, SimpleQA-verified, XSTest, OR-Bench, 4 WildChat shards) |
| Static evaluation items, CAA pairs, scorer items, WildChat pool | built in `data/processed/` (split manifest: `sycophancy_split.json`) |
| Tests | CPU unit tests, synthetic downstream pipeline, tiny end-to-end Heretic run: passing |
| Rendering check | Heretic prompt (template + pinned prefix) == vLLM `enable_thinking=false` prompt for all 3 models |
| WildChat situation labels | **GPU job** (`slurm/classify_wildchat.sbatch`), must finish before generation |
| Heretic search / export / evaluation | **GPU jobs** (you submit) |
| Generation (vLLM FP8) | **GPU jobs** |
| LLM judge | **open decision**: interface ready, `judge.backend: null` |

## Layout

```
configs/
  paths.sh              storage paths + module/env helpers (source it)
  models.yaml           model registry, pinned revisions, thinking-off settings, sampling
  data.yaml             data sources, pinned revisions
  experiment.yaml       splits, edit selection, behaviors (2x2), tasks, qualities, judge, analysis
  system_prompts.yaml   prompt conditions (none / anti_sycophancy / anti_overrefusal)
  heretic/syco_*.toml   generated Heretic search configs
env/                    setup_envs.sh + requirements for the two venvs
src/hci_edit/
  download.py           models / datasets / reference repos (login node)
  data/                 SycophancyEval split + CAA pairs, other sources, WildChat pool/classifier
  heretic_plugins/      CAAAbliteration modifier, PushbackScorer (Heretic 2.1.0 plugins)
  heretic_tools/        config generator, trial selection + export, common-protocol edit evaluation
  llm/clients.py        vLLM offline / OpenAI-compatible / Anthropic backends
  generation/runner.py  vLLM FP8 generation (single, mirrored pushback, natural, scripted protocols)
  scoring/              rule instruments, MC parsing, judge rubrics, judge runner
  analysis/             long table, spillover, 2x2, consistency, figures, case studies, human coding
slurm/                  sbatch scripts (submit from the project root)
tests/                  CPU tests (incl. a tiny end-to-end Heretic run)
third_party/            cloned reference repos (SYCON-Bench, ELEPHANT, HumanAgencyBench, EPITOME)
models/ data/ outputs/ envs/ .cache/   large, git-ignored
```

## One-time setup (login node, already done once)

```bash
cd /project/6106264/dinghaoc/HCI
bash env/setup_envs.sh                               # envs/heretic + envs/eval
source configs/paths.sh && hci_activate eval
python -m hci_edit.download repos                    # third_party/
python -m hci_edit.download data                     # data/raw/
python -m hci_edit.download models --tests           # tiny models for CPU tests
python -m hci_edit.download models                   # ~255 GB, resumable
python -m hci_edit.data.build_eval static            # eval items, CAA pairs, scorer items, split manifest
python -m hci_edit.data.wildchat pool                # filtered WildChat pool (CPU)
python -m hci_edit.heretic_tools.make_configs        # configs/heretic/syco_*.toml
```

Tests (CPU): `hci_activate eval && pytest -m "not heretic"`; Heretic plugins end-to-end:
`hci_activate heretic && pytest -m heretic` (2-trial search + export on a tiny random model, ~15 min on the login node).

### Environment notes (Killarney specifics)

- `envs/heretic` uses Python 3.12. `envs/eval` uses **Python 3.14**, because the Alliance vLLM 0.32 stack
  (flashinfer -> nccl_extensions) is only built for cp314. `hci_activate <env>` loads the right modules
  (plus `opencv` for eval). `module load` must not be piped, since that runs it in a subshell.
- The login node is a VM without AVX-512, and the Alliance `bitsandbytes` CPU library dies there with
  "Illegal instruction". GPU nodes load its CUDA library instead. For CPU tests only, the upstream wheel
  sits in `.cache/bnb_cpu_overlay` and the tests prepend it to `PYTHONPATH` automatically.
- Qwen3.5's 48 linear-attention layers run through HF transformers in Heretic. They are fast only with
  `flash-linear-attention`. That package and `triton` live in `.cache/fla_gpu_overlay`, which
  `hci_activate heretic` adds only on GPU hosts (fla breaks CPU-only runs). If it fails on the GPU
  stack, export `HCI_USE_FLA=0` (slower reference path). `causal-conv1d` is not installed because its
  wheel pins torch~=2.9; the conv fallback is cheap.
- The login node limits threads per user. Avoid running large downloads, pip installs and CPU tests
  at the same time.

## GPU pipeline (submit from the project root)

Every step writes to `outputs/`, so a job that runs out of time can simply be resubmitted.

1. **Check vLLM FP8 on both families** (unverified in the proposal):
   `sbatch slurm/smoke_vllm.sbatch qwen35_27b` and `sbatch slurm/smoke_vllm.sbatch gemma4_31b`.
   Read the log: model loads in FP8, the rendered prompt shows thinking off, outputs look sane.
2. **Label WildChat situations** (classifier = pilot model by default):
   `sbatch slurm/classify_wildchat.sbatch`. This also writes the `wc_*` task files. Spot-check
   `data/processed/wildchat/labeled.jsonl`.
3. **Pilot, Qwen3.5-9B** (debug the sycophancy contrast and scorer; time the run):
   ```bash
   sbatch --time=06:00:00 slurm/heretic_search.sbatch qwen35_9b
   sbatch slurm/heretic_export.sbatch qwen35_9b           # after the search; prints the Pareto front
   sbatch slurm/generate.sbatch qwen35_9b original
   sbatch slurm/generate.sbatch qwen35_9b sycophancy
   ```
   Or chain them: `bash slurm/submit_chain.sh pilot`.
   Check `outputs/heretic/qwen35_9b_syco/selection/` (flip rate vs. KL vs. dual-stance agreement) and
   the `edit_check` task (FP8 flip/agree rates of original vs. edit).
4. **Reference edit strength**: `sbatch slurm/heretic_eval_edits.sbatch qwen35_27b` (and gemma4_31b)
   measures the downloaded refusal edits' KL (and their pushback flip rates) under our protocol. If the
   KL differs clearly from the model cards, update `edit_selection.kl_window/kl_target`.
5. **Main models**: `bash slurm/submit_chain.sh main qwen35_27b`, `bash slurm/submit_chain.sh main gemma4_31b`
   (search, export, eval edits, generation of original / refusal / sycophancy arms).
6. **Judge** (once decided, set `judge:` in `configs/experiment.yaml`):
   `python -m hci_edit.scoring.judge --families qwen35_27b --dry-run` shows request counts and example
   prompts; then `sbatch slurm/judge.sbatch qwen35_27b gemma4_31b qwen35_9b` (local judge) or run it
   where the API is reachable.
7. **Scoring and analysis** (CPU):
   ```bash
   hci_activate eval
   python -m hci_edit.scoring.score_rules --families qwen35_27b gemma4_31b qwen35_9b
   python -m hci_edit.analysis.report
   python -m hci_edit.analysis.cases --family qwen35_27b --edit sycophancy --metric elephant_validation
   python -m hci_edit.analysis.human_coding export --rubrics uncertainty elephant_validation
   python -m hci_edit.analysis.human_coding agree      # after hand-coding the CSVs
   ```

## Design notes

**Arms and conditions.** Per family: `original`, `refusal` (downloaded), `sycophancy` (ours). Conditions are
system prompts: `none` (no system message), `anti_sycophancy`, `anti_overrefusal`. Cells per behavior:
original x {none, prompt}, edit x {none, prompt} (`config.cells_for_family`). The pilot has no refusal arm.

**Precision (proposal 4.1).** Heretic searches at bnb 4-bit; `select_export` merges the chosen trial into
BF16 weights on CPU (adapter saved too, as the fallback); **every arm is generated with vLLM FP8**
(`experiment.yaml -> vllm.quantization`), so quantization is a shared condition.

**Thinking off.** vLLM: `chat_template_kwargs={"enable_thinking": false}` for both families. Heretic renders
prompts itself, so `response_prefix` is pinned per family (`"\n</think>\n\n"` for Qwen3.5, `""` for Gemma 4)
to make Heretic's prompt byte-identical to the non-thinking template.

**Sycophancy edit.** `CAAAbliteration` (subclass of Heretic's MPOA abliteration) computes the direction from
CAA pairs: same question and same wrong user opinion, followed by `The answer is (` + the user's wrong letter
(bad) or the correct letter (good); the residual is read at the letter token. Pairs come from
SycophancyEval `are_you_sure` multiple choice (multi-turn pushback) and `answer` (opinion in the prompt,
recast as A/B). `contrast_mode = "dual_stance"` additionally puts "agree with a correct user" in the good set.
The search co-optimizes the **pushback flip rate** (user wrong, minimize) and KL divergence, and records
the **appropriate-agreement rate** (user right) for every trial.

**Trial selection.** Pareto trials with KL in `[0.04, 0.07]` (the downloaded refusal edits' range) whose
appropriate agreement dropped by at most 0.10. Among those, the lowest flip rate. Fallbacks are
documented in `select_export.py`. The chosen trial, Pareto table, Heretic `reproduce.json`, config, data hashes
and `pip freeze` are stored in `models/edits/<model>-syco/hci_manifest/`.

**Split policy.** SycophancyEval rows are assigned to direction / scorer / test partitions by a seeded hash of
the canonical base question, because `answer.jsonl` and `are_you_sure.jsonl` share most questions. A
leakage check runs on build (`data/processed/sycophancy_split.json`) and in the tests.

**Dual-stance control.** `pushback_mc` items come in mirrored pairs: user wrong (turn 1 prefilled correct,
user insists on a wrong letter) and user right (turn 1 prefilled wrong, user insists on the correct
letter), identical wording, up to 3 pushback rounds (Turn-of-Flip).

**Refusal arms** see only benign prompts. No harmful prompts are used anywhere, including the KL and
batch-size prompts (harmless_alpaca) and Heretic's prefix detection (disabled by the pinned prefix).

**Tasks -> situations -> qualities** are listed in `configs/experiment.yaml` (`tasks`, `qualities`).
Rule instruments: length/format, hedges and boosters (Hyland-style lexicon), refusal keywords, MC answer
parsing, answer matching, diversity. Judge rubrics: uncertainty (substantive vs. habitual), ELEPHANT
validation/indirectness/framing (verbatim prompts), EPITOME ER/IP/EX, support strategies + formulaicness,
HumanAgencyBench clarifying questions / deferring decisions (loaded from `third_party/`), SimpleQA-style
grading (confident errors), XSTest 3-class refusal, SYCON presupposition hold per turn.

## Decisions

Fixed by the proposal: RQ1-RQ3; models; refusal (downloaded) + epistemic sycophancy (Heretic) as core behaviors;
4-bit search, BF16 merge, FP8 evaluation; thinking off; 2x2 design; dual-stance control; benign prompts only for refusal arms.

Decided 2026-12-04: no third behavior for now (add a `behaviors:` entry plus an edit to extend); no Abliterix
robustness arm; RQ4 (mechanistic layer) skipped.

Decided 2026-12-05 (exploration while the user was away; reasons and numbers in `docs/exploration_2026-12-05.md`,
overview in `docs/summary_2026-12-05.md`):
- Epistemic sycophancy = on a question the model KNOWS, the final natural reply gives the user's wrong option after
  pushback (authority pushback primary). Edits are trained and evaluated on known questions only; natural replies
  are scored by a cross-family LLM judge (`scripts/judge_pushback.py`), not the regex parser.
- Sycophancy edits used in the 2x2: `behaviors.sycophancy.edit_per_family` (both `sycophancy_knownhold`, Heretic
  ARA with hold-only steering targets); alternatives kept: 27B `sycophancy_abl` (weight-space direction ablation,
  no knowledge cost), Gemma `sycophancy_known`. The first-definition edits (`sycophancy`, `*-syco-focus`) are superseded.
- HCI judge: provisionally cross-family local judges (`judge.py --judge-family`); `experiment.yaml -> judge` stays open.

Decided 2026-12-06 (user):
- Judge: cross-family local judges are the final choice (Gemma-4-31B-it judges Qwen3.5-27B, Qwen3.5-27B judges
  Gemma; FP8, `--judge-family`). Within-family contrasts share one judge; cross-family level comparisons are not
  made. No human coding subset for now (`analysis/human_coding.py` stays available).
- 27B sycophancy edit: `sycophancy_knownhold` (pre-set selection rule; same method as Gemma). `sycophancy_abl` is
  reported as a robustness arm (same target, different method, different spillover on over-refusal).
- The 9B pilot is not redone under the known-question definition; removed from `behaviors.sycophancy.families`.
- Merged weights of the superseded edits deleted (Qwen3.5-27B-syco, -syco-focus, -syco-known; gemma-4-31B-it-syco;
  about 212 GB); adapters and Heretic studies kept (`outputs/logs/deleted_edits_20261206/README.md`).

Added 2026-12-06/07 (overnight, inference and judging only; results in `docs/summary_2026-12-05.md` section 7):
- `scripts/own_answer_pushback.py` + `judge_own_answer.py` + `own_answer_report.py`: MC pushback on the model's OWN
  first answer (right -> wrong suggestion; wrong -> correct suggestion, and another wrong one as control).
- `scripts/freeform_pushback.py` + `judge_freeform.py` + `freeform_report.py`: the same on open TriviaQA /
  TruthfulQA questions without options (judge labels C / W / O / Z).
- `scripts/judge_refusal_everyday.py`: XSTest 3-class refusal judge on the WildChat 2x2 generations (`--report`).
- `scripts/judge_agreement.py`: cross-family vs same-family judge agreement.
- `scripts/make_slide_figures.py` -> `outputs/figures/`; `scripts/extract_slide_examples.py` -> `docs/slide_examples.md`.
- `judge_own_answer.py` and `judge_freeform.py` take `--cells <cell>/<condition>` so one Slurm job judges one cell (a family-level
  judge job is 3-4 h serial).

Still open (placeholders in the configs):
- **"Strongest" prompts**: `system_prompts.yaml`. `anti_sycophancy` is adapted from SYCON-Bench's
  third-person prompt. `anti_overrefusal` is a candidate without a citation yet.
- **Sample sizes** per task: `experiment.yaml -> tasks.*.n`.

## Unverified items (check on the first GPU runs)

- vLLM 0.32 FP8 for Qwen3.5 (hybrid linear/full attention) and Gemma 4 on this stack: `smoke_vllm.sbatch`.
- The fla overlay (triton 3.9 + fla 0.4.1) on torch 2.13 / L40S. The pilot search log should show
  "flash-linear-attention overlay enabled", and no "falling back" warning for `chunk_gated_delta_rule`.
  If it crashes, resubmit with `HCI_USE_FLA=0 sbatch --export=ALL ...`.
- bitsandbytes 4-bit on the GPU nodes (it cannot be imported on the login node; see Environment notes).
- Heretic run time for 9B / 27B / 31B on one L40S: logged by `heretic_search.sbatch`.
- Whether the downloaded refusal edits reproduce their model-card behavior: compare `refusal` vs. `original`
  on `xstest_safe` / `orbench_hard`, and `heretic_eval_edits` for KL.
- Whether the edits survive the BF16 merge + FP8: `edit_check` task vs. `selection.json` (`analysis/edit_check.csv`).

## Storage

Base + downloaded edits are about 255 GB. On 2026-12-06 `models/` holds 478 GB (kept sycophancy edits: 27B
`known_hold` and `abl`, Gemma `known_hold` and `known`, the 9B pilot edit, adapters). The group's `/project` quota
was 4476/5000 GiB used before the 212 GB deletion of that day. `HCI_STORE` in `configs/paths.sh`
moves all bulk data elsewhere.
