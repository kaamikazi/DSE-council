# Known Limitations

## Pillar 2 seed-variance provenance gap and unrecoverable frozen-run environment — 2026-12-09

- **Silent training-procedure drift discovered on one discarded T4 run.** The first real
  Colab execution of `notebooks/DSE_Watchtower_Qwen3_4B_SeedVariance_ColabPro.ipynb`
  (2026-12-09, Tesla T4) exposed two library-version changes in current Unsloth/TRL that
  silently altered the training procedure:
  - **Example packing defaults ON:** 223 training documents were packed into 129 rows,
    `gradient_accumulation_steps` was silently recomputed from `4` to `2`, and total
    optimizer steps moved to **90**.
  - **`warmup_ratio` was renamed to `warmup_steps`:** passing `warmup_ratio=0.06` to the
    updated API forwarded `0.06` as a step count — yielding effectively zero warmup.
  - That T4 run was discarded and no seed has been scored through `eval_harness` or
    admitted to an aggregate.
- **The 11 dropped rows are a property of the corpus, not of packing — and the real step
  count is 81, not 84.** A second run with `packing = False` still reported `Removed 10 out
  of 223` train rows and `1 out of 46` val rows whose labels were entirely `-100`. These are
  exactly the **10 longest train rows and the single longest val row, all
  `task_b_watchtower_triage`** — dense JSON diagnostic records that exceed
  `max_seq_length = 3072`, so truncation strips the assistant turn. The drop is deterministic
  at this sequence length and identical for every seed, and those rows contribute no gradient
  under any library version. The frozen procedure is therefore
  `ceil(213 / (2 × 4)) × 3 = 81` optimizer steps when the rows are filtered, or 84 when a
  library keeps them. An earlier draft of this entry attributed the drop to packing and
  treated 84 as the only valid step count; that would have excluded every real seed under R8
  and left the arm with no statistics at all. R8 now accepts either `213/81` or `223/84`,
  requires the step count to be the arithmetic consequence of the row count used, and flags
  the aggregate as **procedurally mixed** if admitted seeds do not all share one pair.
- **Notebook and aggregator controls added (R8 and R9).** The notebook now pins
  `FROZEN['packing'] = False`, raises before training on any effective-config drift,
  converts `warmup_ratio` to `warmup_steps = 5` when needed, and writes `effective_config`
  and `hardware` to every per-seed `manifest.json`. To close the provenance gap on the
  aggregation side, **R8 (configuration parity)** and **R9 (hardware parity)** were
  pre-registered in §5.2 of `docs/research/DSE_PILLAR2_FINAL_RESULTS.md` (after the defect
  was observed on the discarded run, before any seed was admitted or scored) and enforced
  in `backend/app/research/llm_distillation/seed_variance.py` with `REQUIRE_MANIFESTS = True`:
  seeds lacking manifests raise `FileNotFoundError`, seeds failing R8 are excluded with
  reasons and never averaged in, and mixed `(gpu, dtype)` admitted runs flag the reported
  sd as `hardware-confounded`.
- **Unfixable provenance gap on the frozen single run itself.** The frozen deployed run's
  own effective training configuration was **never recorded**. That it trained **unpacked**
  is *inferred* from Unsloth printing `"33 steps per epoch, 28 unpacked"` together with the
  original config's `ceil(223 / (2 × 4)) × 3 = 84`. Whether it ran 84 steps (over-length rows
  kept as all-`-100`) or 81 (filtered out) is **not recoverable**, and does not change what
  the model learned, since those rows carry no gradient either way. Its exact library
  versions, GPU model, and numeric dtype (`fp16` vs. `bf16`) are **unknown and
  unrecoverable**. Consequently, **seed 42 in the seed-variance arm is an approximate
  reproduction of the frozen run and cannot be made exact**; any reproduction delta on
  seed 42 (R7) reflects unrecoverable environment drift as well as RNG effects.

## Open design decision: Task B `attention_label` specification (two sub-questions) — 2026-12-08

- **Background (what is authoritative vs. prompt-constructed in `backend/app/services/watchtower.py`):**
  - The `raw_attention_label` formula at `watchtower.py:1904-1906` (`"HIGH_ATTENTION" if score >= 8 else "WATCH" if score >= 4 else "NORMAL"`) is **authoritative** and legitimises reconstructing `raw_attention_label` for legacy `v0.1.0`/`v0.2.0` records where the key was `null`.
  - However, Watchtower **never composes** `raw_attention_label` and `report_label` into a single label and establishes **no precedence** between them: `_classify()` (`watchtower.py:1444-1479`) keeps `report_label` gated (`UNVERIFIED_INSTRUMENT` / non-`ACTIVE` / non-`USABLE` → `DATA_ISSUE`; `NON_EQUITY` → `NORMAL`; short history → `INSUFFICIENT_HISTORY`), sector breadth (`watchtower.py:1565`) uses `raw_attention_label` for `anomaly_count`, and market overview (`watchtower.py:2071-2072`, `:2101-2103`) tallies `raw_counts` and `report_label_counts` **side by side** as two distinct reported quantities.
  - The composite rule (`use raw_attention_label when score>=4 else report_label/NORMAL`) exists **only** in `prompts.py:46`.
- **Three-class breakdown of the 22 divergent retained Task B traces (`reports/llm_distillation/task_b_attention_divergence_breakdown.json`):**
  Across all 128 retained Task B teacher traces (`328` total retained), 22 (`14 train / 3 val / 5 test`) diverge from `derive_expected_attention_label()` (`B`): **3** Class 1 (`undetermined_pending_precedence_decision`), **8** Class 2 (`explained_by_else_branch_notation_ambiguity`), and **11** Class 3 (`teacher_error_under_any_reading`). **The teacher is demonstrably unreliable on Task B `attention_label` — Class 3 alone establishes that — while the correct label for Class 1 and Class 2 remains open** under the two independent sub-questions below:
- **Sub-question 1 — Gate precedence (`Class 1`):**
  - *Question:* Should the `DATA_ISSUE` / data-integrity gate survive `score >= 4`, or does the anomaly score override it above threshold?
  - *Options:* **Option A (gate wins):** an instrument that is `UNVERIFIED_INSTRUMENT`, non-`ACTIVE`, has unusable data, or has insufficient history is `DATA_ISSUE` regardless of attention score (consistent with `_classify()`'s purpose; implies the `prompts.py:46` composite is defective on Class 1). **Option B (score wins above threshold):** as `prompts.py:46` currently states (`raw_attention_label` overrides `report_label` when `score >= 4`; implies Class 1 traces are off-spec).
  - *Scope:* **Class 1 — `3` retained Task B traces (`1 train / 1 val / 1 test`: `task_b_0009`, `task_b_0014`, `task_b_0017`)**. Changes no model weights and no frozen artifact.
  - *Status:* **Undecided.**
- **Sub-question 2 — Else-branch notation (`Class 2`):**
  - *Question:* `prompts.py:46` writes the `score < 4` branch as `"report_label/NORMAL"`, which is ambiguous between `"use report_label"` (`DATA_ISSUE` on all 8 traces, as implemented in `derive_expected_attention_label`) and `"use NORMAL"` (the `raw`/`NORMAL` label, as the teacher read it on all 8 traces). This is a **notation defect in `prompts.py:46` independent of Sub-question 1**; resolving Sub-question 1 does **not** resolve it.
  - *Scope:* **Class 2 — `8` retained Task B traces (`5 train / 0 val / 3 test`: `task_b_0023`, `task_b_0037`, `task_b_0047`, `task_b_0051`, `task_b_0053`, `task_b_0085`, `task_b_0087`, `task_b_0127`)**. Changes no model weights and no frozen artifact.
  - *Status:* **Undecided.**
- **Determinable teacher error unaffected by either sub-question (`Class 3`):**
  - **Class 3 — `11` retained Task B traces (`8 train / 2 val / 1 test`: `task_b_0001`, `task_b_0003`, `task_b_0004`, `task_b_0007`, `task_b_0008`, `task_b_0011`, `task_b_0012`, `task_b_0013`, `task_b_0015`, `task_b_0016`, `task_b_0019`)** are **`teacher_error_under_any_reading`** — neither Sub-question 1 nor Sub-question 2 affects them. Every one of these 11 traces emits `HIGH_ATTENTION` at `score = 4` or `score = 7` (e.g., `task_b_0019` at `score = 4`), matching neither Option A (`DATA_ISSUE`), Option B (`WATCH`), nor the authoritative `watchtower.py:1905` formula (`HIGH_ATTENTION` requires `score >= 8`).
- **Deferral & provenance note:** Both sub-questions must be resolved and argued explicitly in the thesis, not inherited from a prompt comment. Until resolved, neither the teacher label nor the derived composite rule is treated as ground truth for Task B `attention_label`, and no accuracy claim is made on it. Resolving either sub-question in a way that contradicts `prompts.py:46` would require editing `prompts.py` and therefore re-running teacher generation and student retraining, which is why **both sub-questions are deferred alongside the entity-global split retrain** rather than fixed now (preserving the provenance of `prompts.py`, the 351 teacher generations, the frozen 328/23 filter, the trained GGUF, and all three `preds_*.jsonl` eval runs).

## Pillar 1 holdout and Pillar 2 LLM distillation limitations — 2026-12-07

- **Holdout equal-weight benchmark correction (Fix 1).** The initial holdout report
  (`reports/research_distillation/final_holdout_report.json`) built its zero-cost
  equal-weight universe proxy via `portfolio.simulate(..., top_k=146)` with `score=1.0`.
  Because `simulate()` silently skipped any rebalance date with fewer than `top_k` names,
  3 of 7 rebalance periods were dropped while `n_sessions` still spanned the full 420
  calendar sessions (compounding ~240 sessions of loss over a 420-session denominator),
  and `nlargest(146, "score")` broke a 146-way tie by frame order. `portfolio.simulate()`
  now fills short periods rather than silently skipping, resets `held` on any genuinely
  skipped gap, and computes `n_sessions` strictly from compounded period lengths;
  `portfolio.simulate_equal_weight_universe()` weights all eligible names per date without
  `top_k` truncation. The equal-weight reference in `final_holdout_report.json` was
  recomputed in place without touching `trial_ledger.jsonl` (corrected 60-session
  reference: `−23.51%` annualized, `−34.6%` max DD, TV T-bill Sharpe `−1.456` across all
  7/7 rebalances, vs. prior buggy `−26.55%` / `−37.6%` / `−5.888` on 4/7 rebalances).
- **Holdout trial 62 is not bit-reproducible from commit metadata alone.**
  `reports/research_distillation/trial_ledger.jsonl` trial 62 (`final_holdout_2024_2026`,
  holdout evaluation `#1 of 3 permitted`) was executed from a dirty working tree
  (`code.dirty = "yes"`, `git_sha = f118a605`) against a cached panel whose manifest
  records `dataset.sha256 = "not_computed"`. The underlying adjusted CSV was never
  modified, and the holdout has not been re-run so as not to consume evaluation #2, but
  strict commit-and-hash bit-reproducibility is not established for trial 62.
- **Cross-task ticker overlap in the frozen LLM distillation splits (Fix 2).** Within
  each task, document/chunk `group_key` overlap and within-task ticker overlap between
  `test.jsonl` and `train.jsonl ∪ val.jsonl` are both `0`. Across tasks, however, per-task
  namespaced grouping allowed **4 of 33 distinct test tickers** (`BANKASIA`, `DELTASPINN`,
  `REGENTTEX`, `SALVO`) to appear in `train`/`val` under one task and in `test` under
  another (`BANKASIA`, `REGENTTEX`, `SALVO`: Task A PSI in train → Task B Watchtower in
  test; `DELTASPINN`: Task B Watchtower in train → Task A Bangla news in test).
  `corpus_builder.py` now enforces entity-global split assignment for future builds, while
  the already-trained/evaluated frozen splits remain disclosed and programmatically
  audited in `benchmark_summary.md` (retraining on entity-global splits remains open).
- **Circular verifier conformity and teacher-fidelity scoring (Fix 3).** In
  `backend/app/research/llm_distillation/eval_harness.py`, `Verifier Conformity %` is
  scored by the exact same deterministic verifier (`verifier.verify_output`) that filtered
  the 328/351 teacher generations used to train the student — making it a training-filter
  conformity metric, not an independent correctness benchmark (see
  `docs/research/VERIFIER_COVERAGE.md` for the exact per-task syntactic vs. semantic
  coverage map). Likewise, `Teacher Agreement (Primary / Secondary)` measures fidelity to
  verifier-filtered Gemini teacher outputs (`gemini-3.1-flash-lite`: 183 raw;
  `gemini-3.5-flash-lite`: 168 raw), not human-adjudicated ground truth. A blank, blind
  59-item adjudication instrument and fail-closed scoring harness now exist
  (`reports/llm_distillation/human_adjudication_worksheet.jsonl`, companion
  `reports/llm_distillation/ADJUDICATION_INSTRUCTIONS.md`, and
  `backend/app/research/llm_distillation/adjudication.py`), **but no human gold labels
  exist yet** (all 59 rows are strictly empty). Until the human operator fills in all 59
  rows and runs `adjudication.py score`, every Pillar 2 accuracy figure remains
  deterministic filter conformity or Gemini teacher fidelity, and human-adjudicated
  semantic correctness remains unmeasured.
- **Small evaluation sample sizes and wide confidence intervals (Fix 3).** The held-out
  LLM test set has `N = 59` overall (`Task A = 28`, `Task B = 23`, `Task C = 8`), so
  overall proportions carry Wilson 95% CIs of roughly ±7–12 pp, and Task C (`n = 8`) is
  statistically underpowered on its own.
- **Formatting vs. distillation decomposition and tail latency (Fix 4).** Zero-shot
  `qwen3:4b` (`39.0%` verifier conformity; `8.7%` on Task B) is an unprompted-format floor
  whose collapse is driven by JSON schema non-compliance. Adding a fair base-model
  baseline (`qwen3_4b_constrained_1shot`: base `qwen3:4b` with 1-shot exemplar + Ollama
  JSON-Schema grammar decoding) raises Verifier Conformity to `83.0%` (`100.0%` on
  Task B), confirming that most of the `39.0% -> 91.5%` conformity jump is schema
  formatting. Genuine distillation gains appear in semantic teacher fidelity
  (`Teacher Agreement Secondary`: `39.0%` constrained 1-shot → `77.7%` distilled;
  Task B blocking-gate Jaccard `0.0%` → `68.8%`; Task A primary DSE relevance `67.9%` →
  `92.9%`) and operational tail latency on RTX 3050 4 GB (`p95`: `89.2 s` constrained
  1-shot → `24.6 s` distilled; `mean`: `35.5 s` → `11.9 s`). Even after distillation, a
  24.6 s p95 tail latency limits synchronous interactive throughput on a 4 GB laptop GPU.
- **Unchecked empty `blocking_gates` in the frozen verifier filter (Item 5).** The frozen
  328/351 teacher filter (`verifier.verify_output`) was applied without a gate-population
  check (`TaskBOutput.blocking_gates` permits `[]`), so a schema-valid Task B triage
  answer with an empty gate list counts as full conformity — exposed by
  `qwen3_4b_constrained_1shot` emitting `blocking_gates: []` on 23/23 Task B test items
  while scoring `100.0%` Task B Verifier Conformity (`0.0%` Gate Populated). A diagnostic
  audit across all 328 retained teacher traces shows **0 of 128 retained Task B traces
  (0 of 328 total retained traces)** actually had empty `blocking_gates`, while
  `qwen3_4b_distilled` populates gates on 23/23 (`100.0%`). To avoid retroactively
  invalidating the frozen filter provenance and already-trained GGUF, `gates_populated`
  is reported as an additive non-filtering diagnostic only; re-filtering and retraining
  under a stricter gate-population rule remains open work.
- **At-floor primary metrics, marginal overall clearance, and Task B `attention_label`
  prompt-rule divergence (2026-12-08 audit).** Two of the three task-level primary
  agreement metrics sit at their constant-predictor majority floors (**Task B
  `attention_label`: 78.3% majority floor `[AT FLOOR]`**; **Task C
  `answerable_from_excerpt`: 75.0% majority floor at `n = 8` `[AT FLOOR]`**). Overall
  `Teacher Agreement (Primary)` (`84.75%` distilled vs. `74.58%` majority baseline +
  `9.15 pp` Wilson 95% CI half-width = `83.73%`) clears the threshold by only **1.02 pp
  (marginal)** while averaging over those two at-floor components, so quoting it without
  its floor overstates demonstrated capability. Furthermore, `verifier.py`'s additive
  `attention_label_matches_rule` diagnostic (`Task B Prompt-Rule Conformity %`: `0.0%`
  zeroshot, `91.3%` constrained 1-shot, `87.0%` distilled) measures conformity to the
  `prompts.py:46` composite rule — **not** semantic correctness — and is itself at its
  constant `'always DATA_ISSUE'` floor (`20/23 = 87.0%`, identical to distilled;
  `at_floor: true`), so its value lies in flagging target inconsistency rather than
  ranking models. Across all 128 retained Task B teacher traces, **22 of 128** (`14`
  train / `3` val / `5` test) diverge from the `prompts.py:46` composite in three classes
  (`reports/llm_distillation/task_b_attention_divergence_breakdown.json`): **3**
  `undetermined_pending_precedence_decision` (`1/1/1`), **8**
  `explained_by_else_branch_notation_ambiguity` (`5/0/3`), and **11**
  `teacher_error_under_any_reading` (`8/2/1`, e.g., `task_b_0019` emitting
  `HIGH_ATTENTION` at `score = 4` when `watchtower.py:1905` requires `score >= 8`). Class
  3 alone establishes that the teacher is demonstrably unreliable on Task B
  `attention_label`, while Classes 1 and 2 remain open under the two undecided `2026-12-08`
  sub-questions above. Task B `attention_label` has been removed from the blank 59-item human adjudication worksheet
  (which adds ordinal `correct`/`partially_correct`/`incorrect` quality ratings for
  `evidence_spans`, `key_observed_metrics`, `required_operator_actions`,
  `operator_briefing`, and `cited_clauses`; **all 59 rows remain blank pending operator
  adjudication**).

## Out-of-sample validation — 2026-11-23

- The four headline portfolio strategies are **not walk-forward tested and cannot be**:
  their parameters are pre-declared, so no step refits anything. Their segmented results
  support only the weaker claim that one fixed configuration did not depend on a single
  favourable period. Segments are purged by one rebalance interval (three months); the
  output no longer calls itself walk-forward or reports training windows for a step that
  trains nothing.
- The moving-average research surface does select from `PARAMETER_GRID` and now runs a
  genuine purged walk-forward: a 75-session purge between each training block and the
  window that scores it, plus an equal embargo before the final holdout. Series too short
  to support the purge raise instead of reporting a contaminated result as out-of-sample.
- ~~**Combinatorial Purged CV is not implemented.**~~ **Implemented 2026-12-05** for the
  cross-sectional research stream, in `app.research.distillation.cpcv`: a 28-path CPCV
  distribution and a 70-split CSCV probability of backtest overfitting, both purged by the
  label horizon and embargoed by 20 sessions. Results and their limits are in
  `docs/research/DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md`. Two caveats carry forward. On this
  panel 27 of 28 CPCV paths train on data later than they test, and the single exception
  tests a window containing the whole administrative price-floor era, so CPCV cannot speak to
  deployability here — walk-forward remains the headline. And **the four rule-based strategies
  in this repository still have no CPCV check**; this covers the research stream only.
- **Parameter sensitivity remains in-sample.** It runs each grid pair over the full series,
  so it describes the shape of the grid, not out-of-sample stability.
- Re-freezing the three strategy code hashes for this change left every parameter hash
  unchanged, which is the evidence that the edit touched evaluation reporting only and
  redefined no published strategy identity. Reported segment returns do change, because
  purged sessions are no longer scored.

## Milestone 11 governed research data

- No external DSE, DSEX, broker, or licensed-vendor file was supplied or downloaded; verification uses deterministic fixtures only.
- XLSX and Parquet require their controlled pandas engines to be installed. Missing engines fail closed.
- The portfolio analytics foundation does not infer missing realized returns, dividends, volatility, liquidity, or corporate actions.
- Dataset research activation is not market truth, strategy promotion, campaign qualification, or trading authorization.
- Official rules, fees, account terms, timestamps, corporate actions, and broker/API availability still require human-reviewed evidence.

## Authoritative evidence remains unavailable

No authoritative DSE/broker/account evidence or approved real-market research dataset has been supplied. Registry and workflows are implemented, but all rule, fee, and risk matrices remain unapproved. Deterministic fixtures validate mechanics only and are neither real-market evidence nor profitability evidence. Operator reviewer's review is non-independent whenever he is also operator.

## Corrected-B2 completion limitations — 2026-07-15

- The passed three/ten-day campaign is accelerated single-host infrastructure validation, not elapsed DSE sessions, representative market evidence, profitability evidence, or live-trading readiness.
- Two workers, PostgreSQL, Redis, and a scheduler were verified together on this host; there is still no multi-host failover, PostgreSQL replica, Redis HA, or independent control plane.
- Two initial competition harness attempts were aborted due verification-harness defects. Preserved evidence distinguishes them from the later valid pass.
- Campaign checkpoint dumps were non-restorable because Windows PowerShell 5.1 converted binary stdout to UTF-16. Backup/restore scripts are corrected and a later isolated restore passed, but the original dump files remain invalid evidence.
- The fresh PostgreSQL restore was local to the same Docker host, not a clean-machine or cross-host disaster-recovery rehearsal.
- Dependency and secret scans are point-in-time. The test-only pytest pin required an advisory-driven update to 9.0.3 during final verification.
- Public DSE provider timestamp trust, licensed feed certification, 60 independently reviewed real-market paper days, broker approval, legal/compliance, encrypted backups/KMS, and independent alerts remain unresolved.

- **No Real-Money Broker Execution**: The system is strictly paper-trading only. The real-money broker adapter is completely inactive.
- **Scraped Data Lack Timestamps**: The `bdshare` provider collects quotes via public web scraping, which lacks official exchange execution timestamps. Consequently, the system blocks live approvals when using `bdshare` in production to prevent stale-data slippage.
- **Provider Package Availability**: The `bdfinance` provider is unavailable on the host workspace due to missing library installation. It dynamically reports as unavailable.
- **Downgrade Safety Protections**: If the primary data provider fails and the circuit breaker falls back to a provider lacking verified exchange timestamps (like `bdshare`), the system dynamically flags the data as unsafe, blocking any new order proposals or approvals.
- **Corporate-Action Adjustments**: Dividends, splits, rights, and bonus share adjustments depend on manual transaction input logs to reconcile cost basis.
- **Operator-Grade Security**: The API key mechanism (`X-API-Key`) is designed for local operators and single-process development, not multi-user internet-facing environments.
- **No Leverage or Short Selling**: Transactions and backtests simulate cash-only (long-only) operations without leverage.
- **Single Scheduler Process**: Embedded APScheduler is not a distributed queue and must be enabled in only one API process.
- **Process-local Breakers**: Provider circuit-breaker state resets on process restart; job outcomes remain persisted.
- **Timestamp Gate**: bdshare or bdfinance records without a trustworthy market timestamp remain research-only.
- **No Profitability Claim**: Strategy reports are validation evidence, not forecasts or investment advice.
- **Real-provider Blocker**: The latest bdshare smoke test encountered TLS/DNS failures; bdfinance was not installed in the active environment. Real DSE validation is not yet continuous or trustworthy.
- **Calendar Governance**: Configured hours and bands are explicit simulation assumptions that require independent confirmation against current DSE publications.
- **Evidence Charts**: The evidence service emits HTML/JSON/CSV; richer chart exports and a full shadow-portfolio UI remain follow-up validation work.
- **Historical Audit Branch**: The legacy two-writer branch remains preserved in its hash-addressed archive; it is not part of the valid canonical generation.
- **Legacy Audit Evidence**: The historical branch is archived and preserved; only the new canonical generation is operationally valid.
- **Public DSE Providers**: bdshare remains blocked by TLS/DNS failures, and no bdfinance distribution was available from the configured package index.
- **Attestation Scope**: Operator-attested CSV validates workflow reliability, not live-market latency or provider accuracy.
- **Rule and Fee Verification**: Milestone 6 defaults remain assumptions until checked against current official and broker documents.
- **Attestation Truth**: Hashing proves file immutability, not that a human-attested source is correct.
- **Campaign Valuation**: Current summaries emphasize account cash snapshots; robust mark-to-market needs sustained trustworthy DSE history.
- **Accelerated Campaign**: Twenty simulated sessions exercise workflows and recovery branches, not strategy profitability.
- **Local Persistence**: SQLite and in-process APScheduler are not multi-host, high-availability infrastructure.
- **Alert Independence**: Telegram plus console fallback is not independent notification redundancy.
- **Local Metrics**: Metrics endpoints assume localhost isolation and do not replace authenticated monitoring.
- **Editable Environment**: The existing `.venv` has stale editable-install metadata for another workspace. Verification pins `PYTHONPATH` to this repository; recreate `.venv` before routine operation.

## Milestone 7 limitations

- **Distributed runtime unverified**: Docker Compose syntax passes, but the Docker Desktop Linux daemon was unavailable. PostgreSQL migrations, Redis worker delivery, service restarts, PostgreSQL backup/restore, and the Docker 30-day harness were not executed.
- **Emulation is not qualification**: The 30-day SQLite/in-memory run validated workflow logic only. It produced 29 qualifying days and leaves 31; none are claimed as real-market qualification days.
- **No trustworthy live DSE feed**: bdshare still fails verified TLS/DNS and lacks exchange timestamps. No published bdfinance distribution exists on the configured index. The fake certified adapter is test-only.
- **No PostgreSQL replica/failover**: Health metadata is implemented, but no replica, failover manager, or measured failover has been deployed.
- **Outbox boundary**: Delivery is at-least-once. Idempotent consumers can make their database effect once; the overall distributed system is not exactly once.
- **Python lock/advisories**: Dependencies have bounded major-version ranges, not a fully hashed production lock, and no Python vulnerability scanner is integrated.
- **Local authentication**: Role separation, expiring sessions, throttling, and restricted audit access are local controls; there is no enterprise identity provider or hardware-backed key storage.
- **Notification independence**: Telegram/console fallback does not meet independent out-of-band alerting requirements.
- **Data-quality thresholds**: Default thresholds exercise fail-closed logic but require calibration and independent approval against a licensed real feed and actual DSE sessions.
- **Backup encryption**: ACL restriction is automated; encrypted secret/database storage depends on an external approved encryption/key-management process.

## Milestone 8 limitations

- **Machine preflight blocked**: Docker Desktop is installed, but its service/Linux engine was stopped during verification. PostgreSQL, Redis, real workers/scheduler, restarts, and the distributed ten-day campaign remain unverified.
- **Memory headroom**: Available RAM was below the required 4 GB preflight threshold. The start script fails closed until the operator frees memory.
- **Offline incidents are not outages**: Controlled incident reports prove audit/fail-closed workflow behavior, not real process recovery. Real evidence requires the Docker harness.
- **No licensed feed certified**: The certification framework exists; the fake adapter fails its test-only license. Zero real-market days exist.
- **Single-host topology**: The production-like profile has durable stores and independent processes but no PostgreSQL replica, Redis HA, multi-host orchestration, or automatic host failover.
- **Recovery source database**: The clean-machine bundle currently backs up SQLite. PostgreSQL-native clean-machine backup/restore evidence remains blocked with Docker.
- **Secrets and encryption**: Bundles exclude secrets, but independent key management, encrypted database backups, credential rotation, and enterprise identity remain external requirements.
- **Audit freshness**: Vulnerability and license inventories are point-in-time evidence and must be regenerated before each release.
- **Research extra**: `quantstats` is intentionally excluded from operational locks and must not be installed into the paper runtime without separate pinning/review.
- **Existing virtual environment**: The checked-out `.venv` contains stale editable metadata referring to the independent Antigravity workspace. Verification explicitly pins `PYTHONPATH` to this repository; operators should replace that environment from the hash-locked requirements.
- **Optional Playwright metadata**: `@playwright/test` appears only as an optional peer entry in `package-lock.json`; it is not an application dependency or browser-automation implementation.
- **Provider timestamp trust**: Both current public-provider diagnostic reports classify exchange timestamp support as unsupported. Neither provider can authorize paper-order approval under the trusted-timestamp gate.

## Milestone 9 staged limitations

- Stage A PostgreSQL and Redis integration tests are real; Stage B worker behavior and Stage C campaign behavior remain unverified.
- Starting the four Stage B application containers reduced available memory to 2.38 GiB, below the retained 3 GiB runtime margin.
- Commit headroom is ample because of the 23 GiB pagefile, but paging capacity is not treated as a substitute for physical memory.
- SQLite-to-PostgreSQL operational-copy comparison, real restart/outage exercises, distributed campaign, and portfolio onboarding expansion remain blocked/not run.

## Low-memory continuation status (2026-07-15)

- B2 failed due host paging/memory trend; two-worker competition, worker crash/stale lease, dead-letter replay, and all-process simultaneous validation remain blocked.
- PostgreSQL-mid-task restart remains not run because no safe long-running retry fixture exists.
- The 3-day and 10-day accelerated distributed campaigns remain blocked/not run; no real-market evidence exists.
- API, scheduler, and queued-task Redis restart passed only as real serialized B3 exercises.
- SQLite-to-PostgreSQL copy passed in an isolated database; primary-database cutover and PostgreSQL-native backup/restore remain separate blockers.
- Portfolio isolation is test-verified, but no actual real-account statement was imported and no broker credentials/access were used.
- This 16 GiB host remains sensitive to unrelated Oracle/MySQL/SQL Server and user-process pressure.

## Paging-measurement correction (2026-07-15)

- The previous B2 failure reason is invalid because `PageReadsPersec + PageWritesPersec` was labelled “hard paging” and averaged startup activity with steady state.
- The preserved run is not retroactively accepted. B2 remains blocked until a new 120-second-warm-up plus 600-second-steady-state observation uses the corrected counters.
- Windows hard-fault disk reads can be executable, DLL, mapped-file, or pagefile backed. The available counters do not directly attribute every input page to `pagefile.sys`.
- The corrected decision therefore requires sustained hard-fault reads plus memory, pagefile, disk, scheduler, heartbeat, process, or database impact.
## Milestone 10 limitations

- Real-market qualification is `0/60`. The five-day workflow dry-run is synthetic/test evidence and is permanently excluded.
- No licensed provider currently passes. bdshare fails verified TLS/DNS access and cannot supply a trustworthy exchange timestamp; the published bdfinance runtime is unavailable. Operator-attested reviewed files are supported but none were supplied for an actual session.
- No real DSE campaign has been created or started. EOD, review, and weekly workflows are implementation/test evidence only until genuine daily files and a human reviewer are available.
- Reference's portfolio workflow is test-verified, but no actual real-account statement was imported. It remains read-only and isolated from paper holdings.
- PostgreSQL and Redis integration tests passed, but this milestone did not rerun Milestone 9's resource-intensive distributed B2/campaign exercises.
- Market rules, fee assumptions, risk thresholds, execution/slippage assumptions, licensed data rights, independent monitoring, encrypted backup key management, legal/compliance approval, and official broker documentation still require independent approval before any future real-money design.
- Live execution remains absent and disabled. No broker login, password, PIN, OTP, CAPTCHA, Selenium, browser automation, unofficial endpoint, AI approval, or live order path was added.

## Milestone 11 limitations

- The workspace implements evidence collection and review mechanics; no genuine new DSE, broker, account, or licensed market-data evidence was supplied during implementation.
- Deterministic extraction supports CSV/XLSX and simple text-bearing documents. Scanned PDFs and images require careful manual transcription and independent review.
- Source hierarchy is an aid, not a truth oracle. Authenticity, applicability, effective date, supersession, and conflicts still require a human decision.
- Portfolio-statement parsing is a draft workflow and does not cover every broker-specific layout. It deliberately creates no ledger transactions or holdings.
- Dataset quality checks are screening controls, not proof that a source is licensed, complete, exchange-timestamped, or suitable for real-market qualification.
- Approval packs are point-in-time summaries. They cannot approve, activate, promote, create a campaign, or start trading.
- The repository virtual environment may retain editable-package metadata from the independent Antigravity copy. Verification pins `PYTHONPATH` to this repository; rebuilding the environment from locked requirements is recommended.
- Real-market qualification remains `0/60`; profitability and live-trading readiness are not claimed.
