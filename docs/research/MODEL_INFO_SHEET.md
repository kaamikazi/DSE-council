# Model Info Sheet — DSE AutoTrader Thesis (Kapoor & Narayanan, 2023 / L30)

Structured leakage-control and reproducibility disclosure adapted from Kapoor & Narayanan (2023), *Patterns* 4(9), 100804 (`L30`), covering both Pillar 1 (Quantitative Cross-Sectional Research) and Pillar 2 (Verifier-Filtered LLM Distillation for Watchtower Market Intelligence).

---

## Pillar 1 — Quantitative Cross-Sectional Research & Censored-Label Distillation (LUPI)

| Control Dimension | Implementation in `backend/app/research/distillation/` | Verification / Unit Test |
|---|---|---|
| **Dataset Provenance** | Adjusted DSE daily panel (`Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv`, 1,080,313 rows, 486 tickers, 3,173 sessions, 0 duplicates). Rejects duplicate-heavy 1999–2025 file. | `test_load_panel_rejects_the_duplicate_heavy_file` |
| **Feature Timing (Zero Look-Ahead)** | All 14 effective features are strictly causal trailing statistics; within-date percentile ranking is scaler-free (no global mean/std leakage). | `test_feature_lookahead_zero`, `test_rank_invariance_to_monotone_transform` |
| **Session-Aligned Forward Labels** | Labels index global market sessions `t + h`, never row offsets; suspended stocks drop out rather than bridging months. No label may cross the 2020-03-26 → 2020-05-30 market closure. | `test_forward_label_uses_sessions_not_rows`, `test_label_refuses_to_span_closure` |
| **Purged & Embargoed Splits** | Expanding walk-forward folds (`wf_2017`–`wf_2023`) purge every training label whose `ord + h` reaches validation, plus a 20-session embargo. Holdout (`2024-02-01 → 2026-01-22`) is hard-guarded by `HoldoutBreach`. | `test_purge_removes_overlapping_training_labels`, `test_walk_forward_raises_on_holdout_breach` |
| **Label-Permutation Leakage Check** | Real-panel within-date label shuffle collapses Ridge IC from +0.1167 to −0.0036 (`t = -0.33`). | `test_real_panel_shuffle_null_destroys_the_edge` |
| **Phase 3 Privileged-Teacher Firewall (LUPI)** | 4 rules enforced in `phase3_lupi.py`: (1) `z` columns never enter student features; (2) privileged look-ahead `ord + h + L <= train_end_ord` terminates strictly *before* the purge gap; (3) validation/holdout never receive imputed labels; (4) teacher fits on uncensored rows only + mandatory `A18` within-date shuffle null. | `test_phase3_firewall_rejects_privileged_column_in_student_features`, `test_phase3_firewall_rule2_rejects_lookahead_crossing_purge_boundary` |
| **Multiple-Testing Control** | Every fit appends to `reports/research_distillation/trial_ledger.jsonl`; Deflated Sharpe Ratio uses honest `registry.selection_trial_count()`; `t`-stats use `n_eff = n_dates / h` and block bootstrap (`2h = 40`). | `test_t_stat_uses_independent_periods`, `test_only_genuine_selections_deflate_the_sharpe_ratio` |
| **Economic Benchmark** | Verified Bangladesh Bank monthly 364-day T-bill yields (Jun 2023–Jun 2026, averaging 11.26% across holdout) + World Bank WDI deposit rates (`deposit_rate_wdi`, 2012–2025). Unverified rows strictly excluded. | `test_verified_bangladesh_rates_exclude_unverified_and_match_holdout_tbill` |
| **Known Unresolved Limits** | Panel-exit survivorship bounded at 0.93% of eligible name-sessions; vendor-level delisting omission remains unquantified for want of a point-in-time DSE listing register. Broker fee schedule (0.40%) remains an unverified assumption reported across a full cost grid. | Disclosed in `KNOWN_LIMITATIONS.md` & `DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md` |

---

## Pillar 2 — Verifier-Filtered LLM Distillation for Watchtower Market Intelligence

| Control Dimension | Implementation in `backend/app/research/llm_distillation/` | Verification / Unit Test |
|---|---|---|
| **Backtest Decoupling** | LLM outputs **never** enter Pillar 1 return forecasts, portfolio weights, or backtests (eliminates pretraining temporal look-ahead contamination). | Architectural separation (`llm_distillation/` vs. `distillation/`) |
| **Entity / Document Split Disjointness** | Zero `group_key` overlap across `train` / `val` / `test`: Task A split by article/symbol, Task B split by DSE `trading_code` (unseen test tickers), Task C split by PDF page block. | `test_corpus_splits_are_group_disjoint` |
| **Deterministic 5-Check Verifier** | Audits every teacher trace before student training and every student prediction at evaluation: strict Pydantic v2 JSON schema (`extra="forbid"`), official 636-code DSE master match, Bangla/ASCII numeric & ISO date grounding, verbatim evidence/gate grounding, and zero buy/sell safety guard. | `test_llm_distillation.py` (6 unit tests) |
| **Safety Invariant** | Hard regex + schema guard prohibiting buy/sell/accumulate/price-target advice in English and Bangla (`NO BUY/SELL RECOMMENDATIONS`). | `test_safety_invariant_blocks_buy_recommendation` |
| **Provenance Transparency** | Real CC0 Bangla news (`bangla_fin_news_cc0`, Islam et al. 2023 `L2`) and candidate-derived English PSI notices (`synthetic_dse_psi_from_candidates`) are tagged separately in every split. | Recorded in `corpus_manifest.json` & JSONL `source_origin` |
