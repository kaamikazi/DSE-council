# Pillar 2 Final Results — Verifier-Filtered QLoRA Distillation for DSE Watchtower

Updated 2026-12-09 inside `E:\DSE AutoTrader WorkCopy` (§5 seed-variance arm pre-registered; Sections 1–4 unchanged).
Artifacts:
- `reports/llm_distillation/distillation_filter_report.json`
- `reports/llm_distillation/metrics_qwen3_4b_zeroshot.json`
- `reports/llm_distillation/metrics_qwen3_4b_constrained_1shot.json`
- `reports/llm_distillation/metrics_qwen3_4b_distilled.json`
- `reports/llm_distillation/benchmark_summary.md` *(generated directly by `eval_harness.py`)*
- `notebooks/DSE_Watchtower_Qwen3_4B_QLoRA_ColabPro.ipynb`
- `notebooks/DSE_Watchtower_Qwen3_4B_SeedVariance_ColabPro.ipynb` *(seed-variance arm, §5)*
- `backend/app/research/llm_distillation/seed_variance.py` *(seed-variance aggregator, §5)*
- Local 4-bit GGUF & Ollama model: `qwen distillation/Qwen3-4B.Q4_K_M.gguf` (2.50 GB) → `dse-watchtower-qwen3-4b`

---

## 1. Teacher Provenance, Verifier Filtering & Split-Hygiene Audit

- **Teacher models:** `gemini-3.1-flash-lite` (183 raw generations) and `gemini-3.5-flash-lite` (168 raw generations), total **351** audited at `$0` API cost.
- **Deterministic filter pass rate:** **328 / 351 (93.45%)** passed all 5 verifier checks → exported into `train.jsonl` (223), `val.jsonl` (46), `test.jsonl` (59); **23 (6.55%)** rejected (`11` ungrounded ratio numbers, `4` schema validation errors, `3` JSON arrays, `2` unknown DSE tickers, `2` ungrounded Watchtower metrics, `2` non-DSE tag mismatches).
- **Split-hygiene audit (computed directly from `train.jsonl`, `val.jsonl`, `test.jsonl`):**
  - Document/chunk `group_key` overlap: **0**
  - Within-task ticker overlap: **0**
  - Cross-task ticker overlap: **4 of 33 distinct test tickers** (`BANKASIA`, `DELTASPINN`, `REGENTTEX`, `SALVO` — 3 appeared as Task A English PSI in train and Task B Watchtower in test; 1 appeared as Task B Watchtower in train and Task A Bangla news in test). Future builds enforce entity-global split assignment in `corpus_builder.py`.

---

## 2. Three-Way Local RTX 3050 (4 GB VRAM) Benchmark (`N = 59`, Wilson 95% CIs)

> **Important metric caveats:**
> - **Verifier Conformity %** uses the *same* deterministic verifier that filtered the training set (conformity metric, not independent accuracy).
> - **Empty gate list caveat:** A schema-valid Task B triage answer with `blocking_gates: []` counted as full conformity under the frozen 328/351 filter (which is why `qwen3_4b_constrained_1shot` scores 100.0% Task B conformity despite 0.0% Gate Populated). `Gate Populated %` is reported additively below without altering the frozen filter.
> - **At-floor metrics & marginal overall Primary average warning:** Two of the three task-level primary metrics sit at their trivial constant-predictor majority floors (**Task B `attention_label`: 78.3% majority floor `[AT FLOOR]`**; **Task C `answerable_from_excerpt`: 75.0% majority floor at `n = 8` `[AT FLOOR]`**), where **no model demonstrates skill above a constant predictor**. Overall `Teacher Agreement (Primary)` (`84.75%` distilled vs. `74.58%` majority baseline + `9.15 pp` Wilson 95% CI half-width = `83.73%`) clears the threshold by only **1.02 pp (marginal)** while averaging over both at-floor components, and therefore overstates demonstrated capability when quoted without its floor.
> - **Task B `attention_label` prompt-rule conformity (not correctness, at floor, demonstrably unreliable teacher on Class 3, and two open sub-questions):** `Task B Prompt-Rule Conformity %` (`task_b_attention_label_matches_rule_pct`) measures conformity to the `prompts.py:46` composite rule (using the authoritative `watchtower.py:1904-1906` formula to reconstruct legacy `raw_attention_label=None` records), **not** semantic correctness — `watchtower.py` keeps `_classify()` gated (`:1444-1479`) and reports `raw_attention_label` and `report_label` side by side (`:2071-2072`, `:1565`) with no precedence between them. On the derived composite target (20/23 `DATA_ISSUE`), a constant `'always DATA_ISSUE'` predictor scores **87.0%** (identical to `qwen3_4b_distilled`'s `87.0%`; `qwen3_4b_constrained_1shot` = `91.3%`; **`at_floor: true`**), so this diagnostic is also at its floor as a model metric and has value in **flagging target inconsistency rather than ranking models**. Across all 128 retained Task B teacher traces, **22 of 128** (`14 train / 3 val / 5 test`) diverge from the `prompts.py:46` composite (`reports/llm_distillation/task_b_attention_divergence_breakdown.json`): **3** `undetermined_pending_precedence_decision` (`1/1/1`), **8** `explained_by_else_branch_notation_ambiguity` (`5/0/3`), and **11** `teacher_error_under_any_reading` (`8/2/1`, e.g., `task_b_0019` emitting `HIGH_ATTENTION` at `score = 4` when `watchtower.py:1905` requires `score >= 8`). **Class 3 alone establishes that the teacher is demonstrably unreliable on Task B `attention_label`**, while Classes 1 and 2 remain open under the two independent undecided sub-questions in [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md) (`2026-12-08`) and [VERIFIER_COVERAGE.md](VERIFIER_COVERAGE.md). Until resolved, neither the teacher label nor the derived composite is treated as ground truth and no accuracy claim is made on it.
> - **Teacher Agreement (Primary / Secondary)** measures fidelity to verifier-filtered Gemini teacher outputs, not human-adjudicated ground truth (no human-adjudicated gold set exists yet).
> - **`qwen3_4b_zeroshot`** is an **unprompted-format floor**; compare **`qwen3_4b_distilled`** against **`qwen3_4b_constrained_1shot`** (same base `qwen3:4b` with 1-shot verified exemplar + Ollama JSON-Schema grammar decoding) to isolate genuine distillation gains beyond formatting.

| Model Run (`N = 59`) | Verifier Conformity % [95% CI] | Schema Valid % [95% CI] | Gate Populated % (Task B, n=23) [95% CI] | Task B Prompt-Rule Conformity % [95% CI] | Teacher Agreement (Primary) [95% CI] | Teacher Agreement (Secondary) [95% CI] | Mean Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *`majority_class_baseline` (constant predictor)* | n/a | n/a | n/a | 87.0% [67.9, 95.5] (`DATA_ISSUE`) **`[AT FLOOR]`** | **74.6% [62.2, 83.9]** | 27.8% [15.9, 44.0] *(cat. n=36)* | n/a | n/a |
| `qwen3_4b_zeroshot` *(unprompted floor)* | 39.0% [27.6, 51.7] | 52.5% [40.0, 64.7] | 8.7% [2.4, 26.8] | 0.0% [0.0, 14.3] `[AT FLOOR]` | 37.3% [26.1, 50.0] | 36.2% [25.1, 48.9] | 18.8 s | 37.4 s |
| `qwen3_4b_constrained_1shot` *(fair baseline)* | 83.0% [71.5, 90.5] | 94.9% [86.1, 98.3] | 0.0% [0.0, 14.3] | 91.3% [73.2, 97.6] `[AT FLOOR]` | 76.3% [64.0, 85.3] | 39.0% [27.6, 51.7] | 35.5 s | 89.2 s |
| **`qwen3_4b_distilled`** (`dse-watchtower-qwen3-4b`) | **91.5%** [81.7, 96.3] | **98.3%** [91.0, 99.7] | **100.0%** [85.7, 100.0] | 87.0% [67.9, 95.5] `[AT FLOOR]` | **84.8%** [73.5, 91.8] | **77.7%** [65.6, 86.4] | **11.9 s** | **24.6 s** |

---

## 3. Per-Task Breakdown (with `n`, Majority Baselines, and Wilson 95% CIs)

| Task (`n`) | Model Run | Verifier Conformity % [95% CI] | Gate Populated % [95% CI] | Task B Prompt-Rule Conformity % [95% CI] | Teacher Agreement (Primary) [95% CI] | Teacher Agreement (Secondary) [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| **Task A** — Bilingual DSE Disclosures (`n = 28`) | *`majority_class_baseline`* | n/a | n/a | n/a | 71.4% [52.9, 84.7] (`True`) | 28.6% [15.3, 47.1] |
| | `qwen3_4b_zeroshot` | 46.4% [29.5, 64.2] | n/a | n/a | 50.0% [32.6, 67.4] | 42.9% [26.5, 60.9] |
| | `qwen3_4b_constrained_1shot` | 67.9% [49.3, 82.1] | n/a | n/a | 67.9% [49.3, 82.1] | 53.6% [35.8, 70.5] |
| | **`qwen3_4b_distilled`** | **82.1%** [64.4, 92.1] | n/a | n/a | **92.9%** [77.4, 98.0] | **78.6%** [60.5, 89.8] |
| **Task B** — Watchtower Governance Triage (`n = 23`) | *`majority_class_baseline`* | n/a | n/a | 87.0% [67.9, 95.5] (`DATA_ISSUE`) **`[AT FLOOR]`** | 78.3% [58.1, 90.3] (`DATA_ISSUE`) **`[AT FLOOR]`** | n/a (multi-label) |
| | `qwen3_4b_zeroshot` | 8.7% [2.4, 26.8] | 8.7% [2.4, 26.8] | 0.0% [0.0, 14.3] `[AT FLOOR]` | 4.3% [0.8, 21.0] `[AT FLOOR]` | 5.8% [1.3, 23.0] |
| | `qwen3_4b_constrained_1shot` | 100.0% [85.7, 100.0] | 0.0% [0.0, 14.3] | 91.3% [73.2, 97.6] `[AT FLOOR]` | 82.6% [62.9, 93.0] `[AT FLOOR]` | 0.0% [0.0, 14.3] |
| | **`qwen3_4b_distilled`** | **100.0%** [85.7, 100.0] | **100.0%** [85.7, 100.0] | 87.0% [67.9, 95.5] `[AT FLOOR]` | 78.3% [58.1, 90.3] `[AT FLOOR]` | **68.8%** [48.4, 83.9] |
| **Task C** — BSEC/DSE/CDBL Regulatory PDFs (`n = 8`, *underpowered*) | *`majority_class_baseline`* | n/a | n/a | n/a | 75.0% [40.9, 92.9] (`False`) **`[AT FLOOR]`** | 25.0% [7.1, 59.1] |
| | `qwen3_4b_zeroshot` | 100.0% [67.6, 100.0] | n/a | n/a | 87.5% [52.9, 97.8] `[AT FLOOR]` | 100.0% [67.6, 100.0] |
| | `qwen3_4b_constrained_1shot` | 87.5% [52.9, 97.8] | n/a | n/a | 87.5% [52.9, 97.8] `[AT FLOOR]` | 100.0% [67.6, 100.0] |
| | **`qwen3_4b_distilled`** | **100.0%** [67.6, 100.0] | n/a | n/a | 75.0% [40.9, 92.9] `[AT FLOOR]` | **100.0%** [67.6, 100.0] |

### Honest Decomposition of What Distillation Actually Contributed
1. **Most of the raw `39.0% → 91.5%` Verifier Conformity jump is schema formatting:** Constrained decoding + 1-shot prompting alone lifts base `qwen3:4b` from `39.0%` to `83.0%` (and lifts Task B Verifier Conformity from `8.7%` to `100.0%`, though with `0.0%` Gate Populated under Ollama's grammar decoding).
2. **Demonstrated semantic gains are concentrated on the informative non-floor metrics (Task A & Task B blocking gates):** Neither Task B `attention_label` (`78.3%` Teacher Agreement floor; `87.0%` Prompt-Rule Conformity floor; open gate-vs.-score precedence decision in [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md)) nor Task C `answerable_from_excerpt` (`75.0%` majority floor at `n = 8`) demonstrates skill above a constant predictor — and overall Primary agreement (`84.75%`) clears the `83.73%` majority+CI threshold by a marginal `1.02 pp`. Genuine distillation gains over constrained 1-shot appear on **Task A** (`is_dse_listed_event`: `67.9% → 92.9%` vs. `71.4%` floor; `event_type`: `53.6% → 78.6%` vs. `28.6%` floor) and **Task B `blocking_gates`** (`0.0% → 100.0%` populated; `0.0% → 68.8%` gate Jaccard).
3. **3× operational speedup on 4 GB VRAM:** Eliminating the 1-shot prompt overhead and grammar mask cuts mean latency from **35.5 s → 11.9 s** and p95 tail latency from **89.2 s → 24.6 s** on an RTX 3050 Laptop GPU.

---

## 4. Verifier Coverage, Unmeasured Semantic Correctness & Open Design Decision

As documented in [VERIFIER_COVERAGE.md](VERIFIER_COVERAGE.md), every check in `verifier.py` (`schema_valid`, `ticker_valid`, `numeric_date_grounded`, `evidence_grounded`, `safety_invariant_pass`, plus additive diagnostics `gates_populated` and `attention_label_matches_rule`) is purely syntactic, structural, surface-grounding, or prompt-rule conformity; **none tests semantic correctness**. Accordingly, **true semantic accuracy and the overall Gemini teacher error rate are currently unmeasured** — though on Task B `attention_label`, the 11 Class 3 traces in `reports/llm_distillation/task_b_attention_divergence_breakdown.json` already demonstrate teacher unreliability under any reading, while Class 1 (`3` traces: gate precedence) and Class 2 (`8` traces: `report_label/NORMAL` else-branch notation) remain two **undecided open sub-questions** in [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md) (`2026-12-08`); no accuracy claim is made on Task B `attention_label`.

A re-scoped, blank, blind 59-item human-adjudication worksheet (`reports/llm_distillation/human_adjudication_worksheet.jsonl`), companion rubric (`reports/llm_distillation/ADJUDICATION_INSTRUCTIONS.md`), and fail-closed scorer (`backend/app/research/llm_distillation/adjudication.py`) have been prepared, **with zero human labels filled in**. Task B `attention_label` is excluded from human adjudication, and ordinal output-quality fields (`correct` / `partially_correct` / `incorrect`) cover `evidence_spans`, `key_observed_metrics`, `required_operator_actions`, `operator_briefing`, and `cited_clauses`. No human-adjudicated gold set exists until the human operator completes all 59 rows and runs the scoring harness; until then, every score in Sections 2–3 above must be read strictly as deterministic filter conformity, prompt-rule conformity, or Gemini teacher fidelity.

---

## 5. Training-Seed Variance Arm (pre-registered 2026-12-09, results pending)

> **Status: pre-registered, not yet run.** This section fixes the interpretation rules
> *before* any seed has been trained or scored, so the arm cannot be read post-hoc in the
> distilled model's favour. The table below is a skeleton; `reports/llm_distillation/seed_variance_table.md`
> replaces it verbatim once seeds complete. No number in Sections 1–4 changes as a result of
> this arm — the seed arm reports *precision*, it does not restate the point estimates.

### 5.1 Why this arm exists

Every figure in Sections 2–3 comes from **one** QLoRA training run. The distilled-vs-baseline
gaps are therefore confounded with training noise: nothing published so far distinguishes
"distillation moved Task A `event_type` from 53.6% to 78.6%" from "this particular seed did."
The arm retrains the **identical** configuration under
`SEEDS = [42, 101, 202, 303, 404]` on the **same frozen splits** (223 / 46 / 59, asserted at
load) and scores each seed's Q4_K_M GGUF through the **same audited Ollama path** as the
frozen run — constrained `format: "json"` decoding, `num_predict=512`, `num_ctx=4096`,
`repeat_penalty=1.05`, `think=False`.

Only the seed varies, and it varies in all three places that matter: LoRA initialisation
(`random_state`), data order (`data_seed`) and global RNG (`seed`). Everything else is pinned
in the `FROZEN` dict of `notebooks/DSE_Watchtower_Qwen3_4B_SeedVariance_ColabPro.ipynb`.

**Environment caveat.** The original run installed `unsloth trl datasets accelerate
bitsandbytes` unpinned and never recorded the resulting versions, so there is no version set
to pin back to. The seed notebook records versions in every per-seed manifest. Consequence:
this arm measures seed variance **within one library set**, and seed 42 is an *approximate*
reproduction of the frozen run, not an exact one.

The first real execution (2026-12-09, Tesla T4) turned that abstract caveat into two
concrete, named defects, both now guarded in the notebook:

- **Example packing defaults ON in current Unsloth/TRL.** It packed 223 documents into 129
  rows, silently recomputed `gradient_accumulation_steps` from **4 to 2**, and moved the run
  to **90 optimizer steps**. That is a different training procedure, not a different seed,
  and it would have been folded into the reported sd. `FROZEN['packing'] = False` fixes it,
  and a drift guard now raises **before** training if batch size, accumulation, packing, row
  count or step count departs from the frozen values, or if an earlier seed trained for a
  different number of steps. `ALLOW_CONFIG_DRIFT` exists only for deliberately measuring a
  different configuration.
- **The step count is 81, not 84, and the 11 dropped rows are a property of the corpus.**
  With packing off, Unsloth still removes 10 of 223 train rows and 1 of 46 val rows whose
  labels are entirely `-100`. These are exactly the 10 longest train rows and the longest val
  row, all `task_b_watchtower_triage` — dense JSON diagnostic records exceeding
  `max_seq_length = 3072`, so truncation strips the assistant turn. The drop is deterministic
  at this sequence length, identical across seeds, and those rows contribute no gradient
  under any library version. The run is therefore `ceil(213 / 8) × 3 = 81` optimizer steps.
  Whether the frozen run saw 213/81 (rows filtered) or 223/84 (rows kept as all-`-100`) is
  unrecoverable and does not change what the model learned. The guard accepts either and
  requires the step count to be the arithmetic consequence of the row count actually used,
  and to be **the same for all five seeds** — which is the condition the sd depends on.
- **`warmup_ratio` was renamed to `warmup_steps`.** Passing the ratio to the new API forwards
  `0.06` as a *step count* — effectively no warmup. The notebook now detects which keyword the
  installed version accepts and converts to `warmup_steps = round(0.06 × 84) = 5` when needed.

**Hardware must be held constant across seeds.** A T4 has no bf16 and trains in fp16; an L4
or A100 trains in bf16. Splitting seeds across both would fold a dtype difference into the
standard deviation, where it would read as seed noise. Each manifest records GPU and dtype,
and the notebook **refuses to start** a seed whose `(gpu, dtype)` differs from the seeds
already completed in that output directory, naming the mismatch and the override. It stops
rather than warning because R9 is all-or-nothing: `hw_confounded` is true when the admitted
seeds span more than one pair, so it labels the sd of the whole aggregate, not just the odd
seed out. One seed on a different GPU class would therefore cost an hour of training *and*
the clean label on every seed already finished, and Colab allocates whatever GPU is free, so
that is the likely case rather than the unlikely one. `ALLOW_HARDWARE_MIXING = True` overrides
the stop to measure across hardware deliberately and accept the confounded label. Observed
cost on a T4: ~29 min training plus ~22 min merge and GGUF conversion, so 50–60 min per seed
and roughly 5 hours for five.

### 5.2 Pre-registered interpretation rules

| # | Rule |
|---|---|
| **R1** | Report the **mean** across seeds. Never the best seed. Selecting the best of 5 seeds and quoting it beside a single-run baseline would inflate every gap by construction. |
| **R2** | The **headline point estimate stays seed 42**, the deployed artifact. The mean of 5 seeds corresponds to no model that exists and none that can be shipped; the seed spread is a *precision envelope* on the deployed number, not a replacement for it. |
| **R3** | **Seed sd and the Wilson 95% CI are different noise sources and are never summed.** The Wilson intervals in Sections 2–3 are sampling noise on `N = 59` (half-widths ≈ 9–22 pp); seed sd is training noise. At `N = 59` the Wilson interval is expected to dominate by an order of magnitude, and a small seed sd must not be presented as though the benchmark were precise. |
| **R4** | **A small sd on an at-floor metric is degeneracy, not precision.** Task B `attention_label` (78.3% floor), Task B Prompt-Rule Conformity (87.0% floor) and Task C `answerable_from_excerpt` (75.0% floor, `n = 8`) are expected to be pinned at or near their constant-predictor floors across *all* seeds. A sd of 0.0 there means the metric cannot move, not that the model is reliable. These rows carry `[AT FLOOR]` in the generated table. |
| **R5** | **Withdrawal rule for the marginal clearance.** Overall `Teacher Agreement (Primary)` clears its majority+CI threshold (`74.58% + 9.15 pp = 83.73%`) by only **1.02 pp**. If `(seed mean − 1 sd) < 83.73%`, the clearance claim is **withdrawn** and Section 2's "clears the threshold by 1.02 pp" must be restated as *not distinguishable from training noise*. This rule is fixed now, before the seeds are known. |
| **R6** | **Fewer than 3 completed seeds → no sd is reported at all.** Per-seed values are listed and the suppression is stated. A 2-seed "sd" is not a spread estimate. |
| **R7** | **Seed 42 is the reproduction check and is reported first.** A non-trivial delta against the frozen run on any conformity or agreement metric means the library set moved (§5.1), and must be resolved before the other seeds are interpreted. Latency is excluded from the drift check — it tracks host thermal and load state, not the seed. |
| **R8** | **Configuration parity.** A seed is admitted only if its notebook `manifest.json` confirms the frozen procedure: empty `effective_config.config_drift`, `packing` `False` or `"unsupported"`, and a `(train rows, optimizer steps)` pair that is arithmetically consistent with the frozen 2 × 4 batch — **213/81 or 223/84**. (223 is the train split; 10 of those rows exceed `max_seq_length = 3072`, so truncation leaves all labels `-100` and recent Unsloth filters them out. They carry no gradient either way, so both pairs are the same procedure.) A failing seed is **excluded with its reasons**, never silently dropped and never averaged in. Admitted seeds must additionally all share **one** pair, or the spread is reported as **procedurally mixed**. Rationale: packing is a different training procedure, not a different seed. |
| **R9** | **Hardware parity.** If the admitted seeds span more than one `(gpu, dtype)` pair (for example Tesla T4 / `fp16` mixed with L4 / `bf16`), the reported seed sd is **hardware-confounded** and must carry that label. Without it, a precision or GPU difference would be read as seed noise. |
| **R10** | **Scoring parity.** A seed is admitted only if its metrics file records a `scoring_config` equal to the pre-registered one — `disable_thinking: true` (Ollama `think: false` sent), `schema_constrained: false`, `few_shot: false`, `max_items: null`, and `generation_options` `temperature 0.0`, `num_predict 512`, `num_ctx 4096`, `repeat_penalty 1.05`. Seeds that fail are **excluded with reasons**; a metrics file that records no `scoring_config` at all is excluded, never admitted with a warning. Admitted seeds must additionally all share **one** scoring configuration. The frozen `metrics_qwen3_4b_distilled.json` records no `scoring_config`, so R10 cannot compare a seed against the frozen run's recorded configuration: the pre-registered value rests on the measured result that `eval_harness`'s defaults reproduce the frozen headline figures exactly (§5.3), not on a recorded field. Rationale: a scoring flag is a different measurement, not a different seed. |
| **R11** | **Artifact distinctness.** Seeds whose metrics record the same served GGUF blob SHA-256 (`served_model.gguf_blob_sha256`, the SHA-256 of the GGUF file Ollama loaded) were scored from **one** artifact, not two training runs, and **every seed in that group is excluded with reasons** — including a seed whose duplicate was excluded on other grounds, since which label the file belongs to cannot be told. A seed that records no blob SHA-256 is admitted but listed as **unverified** in the generated table, because a failed Ollama identity lookup must never cost a seed. Rationale: different seeds change LoRA initialisation, data order and global RNG, so byte-identical GGUFs can only mean an artifact was registered under the wrong seed label, and counting it twice would shrink the sd. |

*Pre-registration note for R8–R9:* R8 and R9 were added on **2026-12-09** in direct response to the packing and warmup defects observed on one discarded T4 run (§5.1). They were written **after** that defect was found, but **before** any seed was admitted to an aggregate and while zero seeds had been scored through `eval_harness`.

*Pre-registration note for R10:* R10 was added on **2026-12-10** after a §5.3 rehearsal on the deployed artifact (not a seed) showed that `--no-think-flag` silently changes the scoring configuration (§5.3, step 2). It was written while zero seeds had been scored, so failing closed excludes nothing that exists. Under exact equality with one pre-registered value, two admitted seeds cannot differ, so the shared-configuration clause can only fire if the per-seed check is ever relaxed; it is kept so the condition the sd depends on is checked directly rather than inferred.

*Pre-registration note for R11:* R11 was added on **2026-12-10**, once `eval_harness` began recording the served artifact's identity (§5.3, step 2), and while zero seeds had been scored. It guards an operator error in step 2 (`ollama create` run with another seed's `Modelfile` or GGUF); it was not prompted by any observed seed result.

### 5.3 Results

<!-- BEGIN SEED VARIANCE TABLE - replaced verbatim from reports/llm_distillation/seed_variance_table.md -->

*Pending. No seed has been trained or scored.*

To populate (numbered operator sequence — **pass `--report-dir` on every seed run and do not skip step 3**):

1. **Train on Colab Pro:** run `notebooks/DSE_Watchtower_Qwen3_4B_SeedVariance_ColabPro.ipynb`. It writes each seed's Q4_K_M GGUF, deployed-parity `Modelfile`, and `manifest.json` under Google Drive `DSE_AutoTrader_Distillation/seed_variance/seed_<n>/`.
2. **Download GGUFs and manifests, then score each seed directly into the quarantine directory** from `backend/`:
   - Keep a local copy of `DSE_AutoTrader_Distillation/seed_variance/` (preserving each `seed_<n>/manifest.json` intact — `seed_variance` copies rather than moves them).
   - Register each seed's GGUF through Ollama and score it with `--report-dir` pointing at `reports/llm_distillation/seed_variance/` (from `backend/`, that relative path is `..\reports\llm_distillation\seed_variance`):

```powershell
ollama create dse-watchtower-qwen3-4b-seed101 -f Modelfile
```

```powershell
python -m app.research.llm_distillation.eval_harness --model dse-watchtower-qwen3-4b-seed101 --label qwen3_4b_distilled_seed101 --report-dir ..\reports\llm_distillation\seed_variance
```

   - **Do not pass `--no-think-flag`.** It omits the Ollama `think: false` API field, which is a different generation configuration from the one the frozen benchmark was scored under, and the frozen `metrics_*.json` record no scoring flags, so the mismatch is invisible after the fact. Measured by re-scoring the already-deployed `dse-watchtower-qwen3-4b` on the same 59 held-out items (a stand-in for a seed, **not** a seed result): omitting the field changes 29 of 59 raw generations, moves overall Teacher Agreement (Primary) from `84.75%` to `86.44%` and Task A Primary from `92.86%` to `96.43%`, and disagrees with the frozen run on 18 of 30 recorded metrics. Scoring with the default (field sent) reproduces the frozen headline figures exactly — `overall_verifier_pass_pct 91.53`, `schema_valid_pct 98.31`, `primary_agreement_pct 84.75`, and all three per-task Primary values. A seed scored with `--no-think-flag` is not comparable to the frozen single run, so R7's reproduction check would measure the flag rather than the training.
   - **Scoring is deterministic, so the reported sd is training variance and not scoring noise.** Two consecutive runs of the identical artifact under the identical configuration differed on **0 of 30** recorded metrics (one of 59 raw generations differed in wording without changing any gate). Decoding is greedy, `temperature: 0.0`.
   - **Expect a small reproduction residual on grounding and secondary metrics (R7).** Under the matching configuration the deployed artifact still disagrees with the frozen file on 5 of 30 metrics: `evidence_grounded_pct` (`91.53` vs `93.22`), `numeric_date_grounded_pct` (`98.31` vs `96.61`), `task_a_disclosure.numeric_date_grounded_pct` (`96.43` vs `92.86`), `secondary_agreement_pct` (`77.40` vs `77.68`) and `task_b_watchtower_triage.secondary_agreement_pct` (`68.12` vs `68.84`). Since scoring is deterministic, this is drift in the verifier/grounding logic since the frozen file was written, not seed noise. Three further keys (`task_b_n`, `task_b_gates_populated_pct`, and its per-task twin) are absent from the frozen file, which predates them. Read R7's deltas on those metrics as harness-version drift; every headline and per-task Primary metric reproduces exactly.
   - **Each seed's metrics now carry their own scoring configuration (R10), so a mismatch is caught at aggregation instead of going unnoticed.** `eval_harness` appends a `scoring_config` block (`disable_thinking`, `schema_constrained`, `few_shot`, `max_items` and the Ollama generation options) and a `served_model` block to every `metrics_<label>.json` it writes. `served_model` records the GGUF blob SHA-256 that Ollama's `/api/show` names in its `modelfile` and the manifest digest from `/api/tags`, or `null` with the reason when Ollama does not return one; a failed lookup never stops a scoring run. `seed_variance` compares `scoring_config` with the pre-registered value and excludes any seed scored another way, `--no-think-flag` included (its measured effect is the first bullet of this step), with a reason that names the re-score command. Seeds scored by an `eval_harness` older than this change record no `scoring_config` and are excluded the same way. Because a resumed run reuses cached predictions, each new `preds_<label>.jsonl` record also carries its own `disable_thinking` and `generation_options`, and `eval_harness` refuses to resume a file whose cached records contradict the current invocation (delete the file or score under a new `--label`); records written before this change carry only `schema_constrained` and `few_shot`, so only those two can be checked for them. `seed_variance` also reads `served_model.gguf_blob_sha256` and excludes any seeds that share one GGUF (R11), so register each seed from its own `seed_<n>/` folder. Both blocks are appended after the existing keys and survive the additive pass; none of the three frozen `metrics_*.json` gains either one.
   - With `--report-dir`, quarantine is enforced **at write time** rather than by a later move: `eval_harness` writes `preds_<label>.jsonl`, `metrics_<label>.json`, and its additive diagnostics (`task_b_attention_label_matches_rule_pct` and seed-only `majority_baselines`, plus a local quarantine `benchmark_summary.md` and `task_b_attention_divergence_breakdown.json`) strictly inside `reports/llm_distillation/seed_variance/`. Running the additive pass inside the quarantine directory is mandatory so `task_b_attention_label_matches_rule_pct` is populated for R4 and R7, while the frozen `reports/llm_distillation/` files are never touched.
   - If a seed was already scored the old way (without `--report-dir`, landing in `reports/llm_distillation/`), recover with `git restore reports/llm_distillation/metrics_qwen3_4b_*.json` and confirm the three SHA-256 values in §1 before continuing. `--collect` does not undo a rewrite that has already happened.

3. **Run `--collect --manifests-from` and aggregate** from `backend/`:

```powershell
python -m app.research.llm_distillation.seed_variance --collect --manifests-from "<local-path-to>\DSE_AutoTrader_Distillation\seed_variance"
```

   - **Manifest ingestion is mandatory (`REQUIRE_MANIFESTS = True`), not optional.** `collect_seed_manifests()` copies (never moves) each `seed_<n>/manifest.json` from the `--manifests-from` folder into `reports/llm_distillation/seed_variance/seed_<n>/manifest.json`, refuses any frozen basename, and raises rather than silently overwriting a differing existing manifest (identical content is a no-op). Running without `--manifests-from` when manifests are absent fails with a non-zero exit telling the operator the `--manifests-from` flag and Drive path (`DSE_AutoTrader_Distillation/seed_variance`); `--allow-missing-manifests` exists only for a deliberate exception and records `manifest_override_used: true` in the summary JSON.
   - With `--report-dir` enforcing quarantine at write time in step 2, `--collect` acts as a **safety net** rather than the primary quarantine mechanism: if any `_seed<n>` file was accidentally written to `reports/llm_distillation/`, `--collect` sweeps it into `seed_variance/` (ignoring frozen basenames and any local `benchmark_summary.md` inside `seed_variance/`).

> **Why quarantine is mandatory, not cosmetic.**
> `eval_harness.append_additive_diagnostics_to_metrics` (called inside `render_comparison_markdown`
> at the end of every `evaluate_ollama_model` run and on `--render-only`) globs
> **`metrics_*.json`** in its target `report_dir`, feeds every match into
> `compute_majority_baselines`, and **writes the result back to each file**. A seed metrics file
> written into `reports/llm_distillation/` would therefore rewrite
> `majority_baselines.*.best_model_run` and `best_model_pct` *inside the frozen
> `metrics_qwen3_4b_distilled.json`* immediately during scoring (and add seed rows to the frozen
> `benchmark_summary.md`; demonstrated on a throwaway copy in
> `test_seed_variance_clobbering_hazard_demonstrated_and_prevented_by_collect`). Passing
> `--report-dir ..\reports\llm_distillation\seed_variance` enforces quarantine at write time so
> the additive pass runs strictly over seed files inside `seed_variance/` (preserving
> `task_b_attention_label_matches_rule_pct` for R4/R7 without touching frozen baselines). Keep
> `--collect` in step 3 as a safety net, never run `eval_harness` against `reports/llm_distillation/`
> for a seed, and if a seed was ever scored there the old way, recover with
> `git restore reports/llm_distillation/metrics_qwen3_4b_*.json` and re-verify the §1 SHA-256s.

| Metric | Frozen single run (seed 42) | Seed mean | Seed sd [95% CI on sd] | Min | Max | Range | Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Verifier Conformity % | 91.53 | — | — | — | — | — | 0 |
| Schema Valid % | 98.31 | — | — | — | — | — | 0 |
| Gate Populated % (Task B, n=23) | 100.0 | — | — | — | — | — | 0 |
| Task B Prompt-Rule Conformity % `[AT FLOOR]` | 86.96 | — | — | — | — | — | 0 |
| Teacher Agreement (Primary) % | 84.75 | — | — | — | — | — | 0 |
| Teacher Agreement (Secondary) % | 77.68 | — | — | — | — | — | 0 |
| Task A Primary % | 92.86 | — | — | — | — | — | 0 |
| Task B Primary % `[AT FLOOR]` | 78.26 | — | — | — | — | — | 0 |
| Task B Gate Jaccard % | 68.84 | — | — | — | — | — | 0 |
| Task C Primary % `[AT FLOOR]` | 75.00 | — | — | — | — | — | 0 |
| Mean Latency (ms) | 11858.3 | — | — | — | — | — | 0 |
| p95 Latency (ms) | 24551.8 | — | — | — | — | — | 0 |

**Overall Primary clearance under seed variance (R5):** threshold **83.73%**
(majority 74.58% + Wilson 95% half-width 9.15 pp); frozen run **84.75%** (margin **1.02 pp**).
Seed mean and `mean − 1 sd`: *pending*.

**Verdict:** *pending — R5 is decided by the aggregator, not by hand.*

<!-- END SEED VARIANCE TABLE -->

### 5.4 The sd is itself imprecise

With `k` seeds the sample sd has `k − 1` degrees of freedom, so it carries a wide interval of
its own. The aggregator reports a two-sided 95% χ² interval on every sd: at **`k = 5`** it runs
from **0.60×** to **2.87×** the point estimate, and at `k = 3` from **0.52×** to **6.28×**. A
reported sd of `0.6 pp` at 5 seeds is consistent with a true sd anywhere between roughly
`0.36 pp` and `1.7 pp`. Quote the interval, not the bare sd.

### 5.5 What this arm does *not* address

Seed variance is one of several open issues and the narrowest of them. It does **not** touch:

- **Test-set sampling noise** — `N = 59` with per-task `n` of 28 / 23 / 8. This is the dominant
  uncertainty and is already reported as Wilson 95% CIs (R3).
- **Teacher error** — the 11 Class 3 traces in `task_b_attention_divergence_breakdown.json`
  establish the teacher is demonstrably unreliable on Task B `attention_label` under any
  reading. Retraining under 5 seeds does not improve a wrong target.
- **The two open Task B `attention_label` sub-questions** (gate-vs-score precedence; the
  `report_label/NORMAL` else-branch notation) recorded in [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md).
- **Cross-task ticker overlap** — 4 of 33 distinct test tickers. Every seed trains on the same
  contaminated split assignment, so the arm reproduces that leakage 5 times rather than
  measuring it. Fixing it requires the entity-global split rebuild, which is a separate arm.
- **Absence of a human-adjudicated gold set** — all 59 worksheet rows remain blank, so every
  figure above is still filter conformity, prompt-rule conformity, or teacher fidelity, never
  accuracy.

### 5.6 Artifacts

- `notebooks/DSE_Watchtower_Qwen3_4B_SeedVariance_ColabPro.ipynb` — training arm; writes only
  to `seed_variance/seed_<n>/`, resumable, exports a per-seed Q4_K_M GGUF with the **deployed**
  `Modelfile` byte-for-byte.
- `backend/app/research/llm_distillation/seed_variance.py` — aggregator implementing R1–R11
  (with `REQUIRE_MANIFESTS = True` enforcing notebook manifest provenance,
  `PREREGISTERED_SCORING_CONFIG` the R10 scoring configuration, and the served GGUF blob
  SHA-256 the R11 distinctness check); read-only against
  frozen artifacts and hard-refuses to write any frozen filename.
- `backend/tests/test_llm_distillation.py` — **R1–R11, the `seed_variance` CLI, and `eval_harness --report-dir` quarantine are enforced by the
  test suite**: 32 `-k seed_variance` tests covering R1–R11, CLI, manifest-ingestion, clobbering-hazard, the
  end-to-end workflow chain, and edge-case guards, plus 8 `-k eval_harness_` tests (one also matches `-k seed_variance`) verifying write-time `--report-dir` isolation,
  additive-diagnostic retention (`task_b_attention_label_matches_rule_pct`), `report_dir=None` default
  resolution, `--render-only --report-dir` isolation, the recorded `scoring_config`, its survival through the
  additive pass, the refusal to resume predictions generated under another configuration, and the
  served blob reaching R11, plus `test_fetch_served_model_identity_reads_blob_and_digest_and_never_raises`. Each was mutation-tested: breaking a rule or
  quarantine path makes its test fail. The suite also pins the Gate Populated % derivation to the three
  published figures (8.7 / 0.0 / 100.0) and guards the `--collect` / `--manifests-from` path against
  modifying any frozen artifact.
- `reports/llm_distillation/seed_variance/` *(generated)* — quarantined seed outputs:
  per-seed `metrics_qwen3_4b_distilled_seed<n>.json`, `preds_…jsonl`, and copied notebook
  `seed_<n>/manifest.json` (or `manifest_seed<n>.json`), plus `seed_variance_summary.json`
  (admitted/excluded seeds, hardware summary, per-seed values, mean, sd, sd interval,
  reproduction deltas, R5 verdict) and `seed_variance_table.md` (the §5.3 replacement table).
  Kept out of the frozen report directory for the reason given in §5.3.

> **Proxy predictions are excluded from this document.** The seed notebook also writes
> in-notebook `proxy_preds_seed_<n>.jsonl` from unconstrained HuggingFace `generate()`, tagged
> `"generation_stack": "hf_transformers_unconstrained"` and
> `"proxy_comparable_to_frozen_benchmark": false`. Those exist only to confirm a seed trained
> at all. They have no JSON-grammar constraint, so their schema-validity rate is systematically
> lower for reasons unrelated to the seed, and **no proxy number may appear in any table that
> also contains a frozen number.**
