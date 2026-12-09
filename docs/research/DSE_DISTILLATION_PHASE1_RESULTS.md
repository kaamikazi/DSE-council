# Phase 1 results: Gate 1 failed

Run 2026-11-29. Code `backend/app/research/distillation/`, tests
`backend/tests/test_research_distillation.py`, artefacts
`reports/research_distillation/phase1_report.json` and `trial_ledger.jsonl`.

Design and pre-declared gates: `DSE_DISTILLATION_EXPERIMENT_MATRIX.md` §3.
Protocol: `DSE_DISTILLATION_VALIDATION_PROTOCOL.md`.

**The holdout (2024-02-01 → 2026-01-22) was not touched. `holdout_evaluations: 0`.**

---

## 1. Verdict

**Gate 1 FAILED at both horizons. Phase 2 does not run.**

| Clause | h=5 | h=20 |
|---|---|---|
| Harness sane (zero-signal IC ≈ 0) | **PASS** | **PASS** |
| LightGBM − ridge ≥ threshold | **FAIL** (−0.021, needed +0.016) | **FAIL** (−0.038, needed +0.034) |
| LightGBM beats the low-volatility rule | **FAIL** (−0.0004) | **FAIL** (−0.018) |

Three findings, in order of importance.

1. **Non-linearity costs you performance.** A ridge regression on 14 effective ranked
   features beats LightGBM LambdaRank by 0.021 IC at h=5 and 0.038 at h=20, and beats it in
   **six of seven years**. This is not noise and it is not a tuning failure — it is the same
   direction Sikder (2026) reports on DSE, where LightGBM was *significantly worse than a
   naive benchmark* on all three of his panels. Measured here on 376 names and a
   cross-sectional ranking objective he did not test, the result holds.

2. **The forecast is real and good. The strategy is not.** Ridge reaches mean IC **+0.1167**
   at h=20 (*t* = 5.70, ICIR 0.70, 77.2% of days positive, bootstrap 95% CI
   [+0.086, +0.148]). That comfortably clears the Harvey–Liu–Zhu *t* = 3 bar of |IC| ≥ 0.051.
   Converted into a long-only top-15 portfolio it returns **+11.96% gross and +1.17% net** —
   costs take 90% of it. Sharpe (rf = 8%) **−0.393**, max drawdown −40.1%, **DSR = 0.000**.

3. **No model beats the one-line low-volatility rule by a detectable margin.** Ridge exceeds
   it by 0.0197 at h=20, below the pre-declared 0.034 bar. The rule is a single ranked
   feature and no fitting.

**The turnover follow-up (§10) is also now run, and closed.** Six pre-declared policy cells,
forecaster held fixed. Reducing turnover quadruples net return to **5.27%** and cuts cost drag
from 67.5% to 19.2% — the diagnosis was correct — but gross return falls from 11.96% to 8.27%
as the holding period lengthens, Sharpe stays negative at −0.114, and the result sits below
equal-weight buy-and-hold's 6.77%.

**The attribution (§11) is also run, and it is the most important result in this document.**
The standing null — that any edge is just the emerging-market low-volatility effect — is
rejected: 65% of ridge's IC survives orthogonalisation to the risk family at *t* = 4.94. But
add the liquidity family and **only 24.5% remains, at *t* = 1.75**, failing even *t* = 2.
Roughly three quarters of the forecast is exposure to the low-volatility and illiquidity premia
jointly. That explains the economics rather than merely restating them: the edge is largely an
illiquidity premium, and illiquid names are exactly the ones trading costs destroy.

**What this means for the programme.** Per the pre-declared gate, failing the
LightGBM-vs-ridge clause skips Phase 2 entirely: there is no case for building three teachers
and a distilled student on top of a function class that is already losing to a linear model.
Failing the beats-the-rule clause is the stop rule for the programme as a whole. **Phase 3
(censored-label distillation) remains open**, because it is gated on Gate 1's first clause
only and repairs the *label* rather than the function class — a different mechanism.

---

## 2. What was run

| | |
|---|---|
| Dataset | `Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv` — 1,080,313 rows, 486 tickers, 3,173 sessions, 0 duplicate keys, 0 nulls |
| Universe | 20d ADV ≥ 5,000,000 BDT, close ≥ 10 BDT, ≥ 250 prior sessions, next bar exists, not band-locked on the decision day |
| Analysis rows | 310,563 (h=20) / 312,944 (h=5), 376 tickers, median 122 names per session |
| Features | 17 declared, **14 effective** (see §7 — three carry no cross-sectional information; the earlier "16 declared, 13 effective" was a miscount, corrected in [Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) §1) |
| Target | Cross-sectional rank of forward return; h=5 for selection, h=20 for evaluation |
| Validation | Purged expanding walk-forward, 7 folds, purge = h, embargo = 20 sessions |
| Independent periods | 577 at h=5, **142** at h=20 (119 in the modelling frame, 66 in the out-of-sample validation blocks) |
| Labels dropped | 5,390 to a missing bar at t+h, 2,594 to the 2020 closure (h=20) |
| Trials | **24 of 24 budget** — see §9 |

Folds. Training begins 2013-10-24 rather than the panel start, because the universe gate
requires 250 prior sessions and the longest feature lookback is 120.

| Fold | Train | Purge ends | Validate |
|---|---|---|---|
| wf_2017 | 2013-10-24 → 2016-12-29 | 2017-02-26 | 2017-02-27 → 2017-12-28 |
| wf_2018 | … → 2017-12-28 | 2018-02-26 | 2018-02-27 → 2018-12-27 |
| wf_2019 | … → 2018-12-27 | 2019-02-26 | 2019-02-27 → 2019-12-30 |
| wf_2020 | … → 2019-12-30 | 2020-02-25 | **2020-05-31** → 2020-12-30 |
| wf_2021 | … → 2020-12-30 | 2021-02-28 | 2021-03-01 → 2021-12-30 |
| wf_2022 | … → 2021-12-30 | 2022-02-27 | 2022-02-28 → 2022-12-29 |
| wf_2023 | … → 2022-12-29 | 2023-02-26 | 2023-02-27 → 2023-12-28 |

`wf_2020` is the closure handling working as intended: the purge boundary landed inside the
67-day shutdown, so validation resumes on the first session after the market reopened.

---

## 3. Forecast results

Out-of-sample, walk-forward, censored observations excluded from scoring.

### h = 20 (evaluation horizon)

| Model | mean IC | SD | *t* | ICIR | days > 0 | bootstrap 95% CI | P(IC ≤ 0) |
|---|---|---|---|---|---|---|---|
| E1a zero-signal | −0.0014 | 0.091 | −0.12 | −0.02 | 49.4% | [−0.006, +0.003] | 0.729 |
| E1b low-volatility rule | +0.0970 | 0.191 | 4.15 | 0.51 | 71.3% | [+0.059, +0.135] | 0.000 |
| E1c momentum, long | −0.0828 | 0.193 | −3.50 | −0.43 | 36.4% | [−0.118, −0.048] | 1.000 |
| E1c momentum, **reversed** | +0.0828 | 0.193 | +3.50 | +0.43 | 63.6% | [+0.048, +0.118] | 0.000 |
| **E2a ridge** | **+0.1167** | 0.167 | **5.70** | **0.70** | **77.2%** | **[+0.086, +0.148]** | **0.000** |
| E2b LightGBM LambdaRank | +0.0785 | 0.136 | 4.78 | 0.59 | 72.3% | [+0.056, +0.104] | 0.000 |

### h = 5 (selection horizon)

| Model | mean IC | *t* | days > 0 |
|---|---|---|---|
| E1a zero-signal | +0.0009 | 0.17 | 50.8% |
| E1b low-volatility rule | +0.0852 | 7.12 | 67.6% |
| E1c momentum, long | −0.0513 | −4.48 | 39.2% |
| **E2a ridge** | **+0.1054** | **9.72** | 72.0% |
| E2b LightGBM LambdaRank | +0.0848 | 10.06 | 72.0% |

Two notes on reading these. LightGBM has the **lowest IC dispersion** (SD 0.136 vs ridge 0.167)
and therefore a competitive *t* and ICIR despite a materially lower mean — it is more
consistent and less right. And the momentum rows are the same signal twice: the long leg is
reported so the reversed leg is not a straw man, which is why E1c cost two trials.

**Cross-sectional momentum is reversal on DSE, confirmed out-of-sample.** The audit measured
−0.058 in-sample; walk-forward gives −0.0828. The repository's `cross_sectional_momentum`
strategy and its −67.58% drawdown were trading the wrong leg.

---

## 4. The economic result

Best h=20 forecaster (ridge), long-only top-15 equal weight, 20-session rebalance, next-open
fills, existing cost model. 66 rebalances over 1,607 sessions.

| | |
|---|---|
| Annualised **gross** | **+11.96%** |
| Annualised **net** | **+1.17%** |
| Annualised volatility | 17.44% |
| Sharpe, excess over rf = 8% | **−0.393** |
| Sortino | −0.670 |
| Max drawdown | −40.1% |
| Calmar | 0.029 |
| **Breakeven risk-free rate** | **1.17%** |
| Mean turnover per rebalance | **79%** |
| Cumulative cost drag | 68.3% |
| **Deflated Sharpe Ratio** (24 trials, 66 periods) | **0.000** |

An IC of 0.117 with 77% of days positive is a genuinely strong cross-sectional forecast. It
produces a strategy that does not clear a Bangladeshi savings rate. The failure is in the
**decision policy, not the forecast**: 79% turnover every 20 sessions against a 1.30%
round-trip cost consumes 10.8 percentage points of an 11.96% gross return.

Cost surface across the existing scenario grid:

| fee ↓ / slippage → | 0.00% | 0.10% | 0.25% | 0.50% |
|---|---|---|---|---|
| **0.10%** | **+10.23%** | +8.53% | +6.03% | +1.96% |
| **0.40%** (baseline) | +5.20% | +3.57% | **+1.17%** | −2.73% |
| **0.75%** | −0.41% | −1.96% | −4.25% | −7.96% |

Only the most optimistic corner reaches +10.23%, against equal-weight buy-and-hold's 6.77% in
`README.md` — and at a −26.9% drawdown there versus buy-and-hold's −42%. At the repository's
own baseline assumption the strategy returns +1.17%. **Nothing in this table clears the ~7.1%
hurdle that `README.md` already identified as the real bar**, except the corner that assumes a
0.10% fee and zero slippage.

This reproduces Fischer & Krauss (2018) — predictive skill that does not survive transaction
costs — on DSE, at the horizon and cost structure the existing four strategies already use.

---

## 5. Leakage verification

An IC of 0.117 at *t* = 5.70 is strong enough that it had to be shown not to be leakage before
being reported.

**The decisive test: permute the real panel's labels within each date and refit.**

| Model | Real labels | *t* | Shuffled labels | *t* |
|---|---|---|---|---|
| E2a ridge | +0.1167 | 5.70 | **−0.0036** | −0.33 |
| E1b low-volatility | +0.0970 | 4.15 | **+0.0014** | +0.12 |

The edge collapses completely. Permanently captured as
`test_real_panel_shuffle_null_destroys_the_edge`, left unmarked so it runs every time — a
leakage check that only runs on opt-in protects nothing.

Suite state: **20 of 20 tests pass. `mypy --strict` clean across 141 source files.
`ruff check` clean.** The structural guarantees under test:

| Test | Guarantee |
|---|---|
| `test_feature_lookahead_zero` | Multiplying every bar after a cut session by 3 leaves all features at or before the cut bit-identical |
| `test_forward_label_uses_sessions_not_rows` | A ticker suspended across the horizon gets no label, never a stale one |
| `test_label_refuses_to_span_closure` | No label crosses the 2020 shutdown |
| `test_purge_removes_overlapping_training_labels` | No surviving training label reaches into validation; embargo gap ≥ 20 sessions |
| `test_walk_forward_raises_on_holdout_breach` | A fold reaching 2024-02-01 raises rather than being trimmed |
| `test_splits_are_by_date_not_observation` | All names on a date fall on one side |
| `test_rank_invariance_to_monotone_transform` | The rank transform is scaler-free, so normalisation cannot leak |
| `test_t_stat_uses_independent_periods` | *t* is computed on n_dates / h, not on stock-days |
| `test_load_panel_rejects_the_duplicate_heavy_file` | The 1999–2025 file's 68,739 duplicate keys cause a refusal |

---

## 6. Two defects found and fixed

Both were in code or tests I wrote in this session, and both are recorded because a results
document that hides its own corrections is not evidence.

**1. The closure span was off by one session.** `CLOSURE_SPANS` was written as
`("2020-03-25", "2020-05-31")` — the two sessions that *bracket* the shutdown rather than the
shutdown itself. `closure_boundary_ords()` therefore returned 2020-03-24, and a label starting
exactly on 2020-03-25 was treated as valid although its forward window spanned 67 days of
closed market. Corrected to `("2020-03-26", "2020-05-30")`, caught by
`test_closure_boundary_detected_in_real_panel`. Phase 1 was rerun in full; results moved by
less than 0.004 IC, which is the expected size of a one-session fix, and the first run's 12
trials remain in the ledger.

**2. The shuffle-null test was passing vacuously.** Its synthetic fixture had 900 sessions
against `MIN_TRAIN_SESSIONS = 750`, which left ~520 training sessions and generated **zero
folds** — so the most important leakage test in the suite ran no folds and asserted nothing.
Fixture extended to 1,800 sessions, and every fold-dependent test now asserts it received
folds. This is why §5's real-panel shuffle exists: the synthetic version can only show that
the pipeline does not fabricate signal from noise, never that a measured edge is genuine.

A third item, in the audit rather than the code: the research report's §3.6 claim that a
return cluster near ±2.00% was a circuit tier **was wrong**, and is corrected there. The tier
table is a step function of price (10% / 8.75% / 7.50% / 6.25%), measured in
`diagnostics/08_measure_circuit_bands.py`.

---

## 7. What the models actually learned

Mean ridge coefficients across the seven folds, h=20 (all inputs are within-date percentile
ranks, so coefficients are directly comparable):

| Feature | Coefficient | Reading |
|---|---|---|
| `r_range_20` | **−0.1101** | Narrow trading range is attractive — the risk axis |
| `r_turnover_20` | **−0.0787** | **Low turnover is attractive** |
| `r_mom_60` | +0.0616 | Positive *conditionally*, though its univariate IC is −0.058 |
| `r_vol_20` | +0.0495 | Positive conditionally, with `range_20` absorbing the risk effect |
| `r_ret_5` | −0.0337 | Short-term reversal |
| `r_mom_20` | −0.0320 | Reversal at 20 sessions |
| `r_downside_dev_20` | −0.0273 | Downside risk penalised |
| `r_ma50_dist` | −0.0269 | Distance above the 50d MA penalised |
| `r_c_lock_share_20` | +0.0157 | Recent locked days mildly attractive — a floor-era effect |
| `r_amihud_20`, `r_mom_120`, `r_vol_60`, `r_zero_ret_share_20`, `r_c_zero_share_20` | < 0.013 | Negligible |
| `r_mkt_vol_20`, `r_mkt_mom_60`, `r_mkt_dd` | **exactly 0.0000** | **Carry no information — see below** |

Three observations.

**The three market-state features are dead by construction.** They are identical across all
names on a given date, so their within-date percentile rank is the constant 0.5 and they
contribute exactly nothing. The declared feature count of 17 is really **14** (an earlier
version of this section said 16 and 13; both were miscounts, corrected in
[Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) §1). This is a design
defect in the feature specification, not a finding about markets: market state cannot enter a
purely cross-sectional rank model as a rank. To use it, it must enter as an interaction with a
stock-level feature, or the model must be conditioned on it. Reported rather than quietly
dropped, because it changes the effective dimensionality the power calculation applies to.

**The risk axis dominates, but it arrives as range rather than volatility.** `r_range_20`
carries the largest coefficient and is also LightGBM's top feature by gain. The audit's
measurement that mean range and low volatility are the same factor (IC-series correlation
−0.95) is confirmed: the model loads on one of them and assigns the other a small
compensating positive weight. The standing null from `DSE_DISTILLATION_RESEARCH.md` §5 — *any
measured edge is the emerging-market low-volatility effect* — is **not refuted by this run**,
and the formal attribution regression against a low-volatility decile portfolio has not yet
been run. That remains owed.

**Low turnover is a genuine second axis, and it was not in the audit's three-family story.**
A coefficient of −0.079 on turnover rank, inside a universe already filtered to ADV ≥ 5M BDT,
says that among liquid DSE names the less-traded ones outperform. That is a liquidity or
size premium and it deserves its own test.

LightGBM's gain importance is spread far more evenly — top feature only 12.3%, with ten
features between 6% and 13% — which is consistent with it diluting a low-dimensional signal
across correlated inputs and is a plausible mechanism for why it loses to ridge here.

---

## 8. Stability, and the floor-era artefact

Mean IC by era, h=20:

| Model | E_pre | E_recover | **E_floor** | **E_unwind** |
|---|---|---|---|---|
| E1b low-volatility | +0.0841 | +0.0691 | **+0.1497** | **+0.3120** |
| E2a ridge | +0.0964 | +0.0895 | **+0.1864** | **+0.2935** |
| E2b LightGBM | +0.0476 | +0.0638 | **+0.1504** | **+0.2877** |

By year:

| Year | low-vol | ridge | LightGBM |
|---|---|---|---|
| 2017 | +0.0631 | +0.0956 | +0.0410 |
| 2018 | +0.0668 | +0.0711 | +0.0316 |
| 2019 | +0.1242 | +0.1235 | +0.0710 |
| 2020 | +0.0224 | +0.0652 | +0.0606 |
| 2021 | +0.0755 | +0.0882 | +0.0667 |
| 2022 | +0.1853 | +0.1958 | +0.1068 |
| 2023 | +0.1115 | +0.1562 | +0.1640 |

**Ridge IC roughly doubles during the price-controlled era** (+0.186 floor, +0.294 unwind,
against +0.096 pre-2020 and +0.090 in recovery). This is the artefact the audit predicted:
when half of all stock-days are pinned, a model that ranks on realised range and turnover is
partly ranking on *which names are still allowed to move*. The `+0.0157` coefficient on
`r_c_lock_share_20` is the same effect, visible directly.

The honest reading is that the headline +0.1167 is inflated by 18 months of administrative
price control, and the **pre-floor, non-recovery estimate of about +0.09 to +0.10 is the
number that should be carried forward.** That is still a real forecast and still clears the
*t* = 3 bar. It is also still annihilated by costs.

LightGBM is the weakest model in five of seven years and only wins in 2023 — the most
heavily censored year in the sample. A model whose single best year is the one where half the
labels are mechanically zero is not a model to build an architecture on.

---

## 9. Trials, budget and what is owed

**The Phase 1 trial budget is fully spent: 24 of 24.** The first run logged 12 trials, the
rerun under the corrected closure span logged 12 more. Both are in
`reports/research_distillation/trial_ledger.jsonl` with distinct config hashes, which is the
correct accounting — the rerun was a real refit, not a bookkeeping event. Any further Phase 1
work is over budget and must be declared in the Deflated Sharpe Ratio. The DSR reported in §4
already uses 24.

Owed. Items 1–5 are discharged (1 in Phase 1c; 2, 3, 4 and 5 in
[Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) on 2026-12-05/06). Only item 6 remains:

1. **The low-volatility attribution regression.** The standing null has not been formally
   tested. Until it is, "ridge forecasts DSE returns" cannot be distinguished from "ridge is a
   low-volatility portfolio".
2. ~~**A paired test of ridge against the low-volatility rule.**~~ **DISCHARGED 2026-12-06** —
   [Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) §8. The suspicion was right: the two IC
   series correlate at 0.86, so differencing within date cuts the SD from ≈0.19 to 0.098 and
   the marginals were the wrong instrument. Ridge beats the rule by **+0.0197** on the full
   sample, bootstrap [0.003, 0.037], p(≤0) = 0.012. **But in the clean pre-floor era the
   paired difference is +0.0163 with a bootstrap spanning zero, [−0.005, 0.036],
   p(≤0) = 0.0725** — so ridge's advantage over the low-volatility rule is *not* established
   there, and the standing null is weakened rather than rejected. The paired *t* of 5.07
   disagrees, but it assumes an independence that overlapping 20-session labels violate;
   quote the bootstrap. The advantage is largest in `E_floor` (+0.0366) and smallest in
   `E_pre` (+0.0124), the same floor-era pattern as the raw IC.
3. ~~**The CPCV robustness check and PBO.**~~ **DISCHARGED 2026-12-05** —
   [Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) §4–6. CPCV over 28 paths gives mean
   IC +0.1241 (SD 0.0254, 28/28 positive), consistent with the walk-forward +0.1167; PBO
   over 70 CSCV splits and four configurations is 0.0000. Neither changes the conclusion.
   Note the limitation Phase 1d quantifies: 27 of the 28 paths are structurally impossible,
   and the one that is not tests a window containing the whole floor era, so CPCV cannot
   speak to deployability on this panel at all.
4. ~~**The survivorship bound** from the 1999–2025 file's delisting evidence.~~
   **DISCHARGED 2026-12-06** — [Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) §9, and the
   premise was false. That file has no usable delisting evidence: 80% of its apparent
   delistings fall in December (21 on Dec 5 alone) while the file itself runs to late
   December every year, and 4 of the 5 cases testable against the adjusted panel kept
   trading for 549–1,001 sessions after their supposed death. The field records assembly
   truncation. Measuring instead what the adjusted panel's own exits imply: **0.93% of
   eligible name-sessions**, since only 8 of 52 exiting names ever passed the liquidity
   gate. Vendor-level survivor selection stays unquantified for want of a listing register,
   and must be disclosed rather than claimed excluded.
5. ~~**A fix or removal of the three dead market-state features**, and a re-derivation of
   the required effect sizes.~~ **DISCHARGED 2026-12-05** — removed from `features.CONTEXT`
   in [Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) §1–3, with a proof that dropping
   them changes no prediction and so incurred no trial. The re-derivation this item asked
   for is **not needed**: the §6.2 bars are `t · SD(IC) / √n_periods` and contain no
   feature-count term. They reproduce exactly at 0.034, 0.051 and 0.016.
6. **Ablations A5–A12** (feature-family drops, listwise vs pairwise, direction vs ranking).
   Each is a trial and the budget is gone, so these need an explicit budget extension.

---

## 10. Phase 1b: the turnover experiment

Run 2026-11-29, after §1–§9. Artefact `reports/research_distillation/phase1b_policy_report.json`.

**Question.** §4 showed the failure is in the decision policy, not the forecast. Does reducing
turnover rescue the net return?

**Design.** Only the policy varies. The forecaster is the identical pre-declared ridge
configuration refitted on the same folds, so the scores are Phase 1's scores and the mean IC is
unchanged at +0.11672 (*t* = 5.701). Pre-declared grid fixed before the first run: rebalance ∈
{20, 60} sessions × hysteresis band ∈ {1×, 2×, 3×} top_k, at top_k = 15. Six cells. The
(20, 1×) cell is the Phase 1 control, not a candidate.

The hysteresis band is the lever that matters: a held name is retained while it stays inside the
top `buffer_k`, and is sold only when it drops out of that wider band, instead of being sold
whenever it leaves the top 15.

| Rebalance | buffer_k | Gross % | **Net %** | Turnover % | Cost drag % | Sharpe | Max DD % | Periods |
|---|---|---|---|---|---|---|---|---|
| 20 | 15 *(control)* | 11.96 | **1.27** | 79.5 | 67.5 | −0.388 | −40.1 | 66 |
| 20 | 30 | 11.67 | 2.74 | 66.1 | 56.1 | −0.312 | −35.6 | 66 |
| 20 | 45 | 10.01 | 2.42 | 56.6 | 47.9 | −0.316 | −38.6 | 66 |
| 60 | 15 | 6.99 | 3.26 | 86.4 | 24.1 | −0.213 | −34.9 | 22 |
| 60 | 30 | 7.86 | 4.51 | 77.0 | 21.4 | −0.142 | −33.6 | 22 |
| **60** | **45** | 8.27 | **5.27** | 69.1 | 19.2 | **−0.114** | −34.0 | 22 |

**Answer: yes, and it is not enough.**

The diagnosis was right. Moving from 20-session full reconstitution to 60-session rebalancing
with a 3× hysteresis band **quadruples net return, 1.27% → 5.27%**, cuts cumulative cost drag
from 67.5% to 19.2%, and improves max drawdown from −40.1% to −34.0%. Every cell beats the
control. The ordering is monotone in both levers, which is what a real effect looks like rather
than a lucky cell.

And it still fails. The classic tradeoff shows up exactly as expected: **gross return falls as
holding lengthens** (11.96% → 8.27%) because a 20-session signal decays over a 60-session hold.
Net return is bounded by that decay. The best cell returns 5.27% with a breakeven risk-free
rate of 5.27% and a Sharpe of **−0.114** against rf = 8% — better than −0.388, still negative.
It is below equal-weight buy-and-hold's **6.77%** in `README.md` and below the ~7.1% hurdle
that document already identified as the real bar.

Deflated Sharpe of the best cell: **0.0063**, at 36 cumulative trials and 22 periods, with an
expected-maximum Sharpe under the null of 0.458. Twenty-two rebalances is very few, so the
60-session cells are noisy and their ranking against each other should not be trusted; only the
direction of the effect is solid.

**Two accounting notes.** The control cell reads 1.27% where §4 reported 1.17%. The cost
denominator was corrected between the two runs: cost is now charged against the number of
positions actually held, matching `gross`, which is the equal-weight mean over filled names.
Dividing by `top_k` charged cost against slots holding nothing. The §4 figure is superseded by
1.27%; the conclusion is unaffected. And this sweep spent **6 trials beyond the Phase 1 budget**
— the ledger now stands at **36** and the DSR above uses that full count, which is the
conservative treatment.

**Still not varied, and therefore still untested:** `top_k`, inverse-volatility weighting, an
explicit expected-edge threshold calibrated to cost, and any finer grid. Each needs its own
declared budget.

---

## 11. Phase 1c: factor attribution — what the edge actually is

Run 2026-11-29. Artefact `reports/research_distillation/phase1c_attribution_report.json`.

**The standing null**, declared in `DSE_DISTILLATION_RESEARCH.md` §5 before any model was
fitted: *any measured edge is an exposure to the emerging-market low-volatility effect rather
than a forecasting gain.* §7's coefficients, loading hardest on `r_range_20`, made it urgent.

Three pre-declared tests. No model selection, no new forecaster — the ridge configuration and
its scores are Phase 1's.

### (a) Forecast level

Per-date ridge IC regressed on per-date low-volatility-rule IC, 1,334 dates:

```
IC_ridge  =  +0.0441  +  0.7488 x IC_lowvol        R² = 0.731
             (t = 4.16 on 66 independent periods)   (t = 60.2)
```

The two IC series correlate **0.855**. Ridge adds +0.044 IC beyond the factor, significant on
the honest period count.

### (b) Orthogonalised score — the sharpest test

The ridge score residualised within each date on control features, then the residual's IC:

| Control set | Controls | Residual mean IC | *t* | ICIR | Days > 0 | Bootstrap 95% CI | % of raw IC retained | Clears *t* = 3 bar (0.051)? |
|---|---|---|---|---|---|---|---|---|
| **Risk only** | vol_20, range_20, downside_dev_20, vol_60 | **+0.0763** | **4.94** | 0.61 | 72.9% | [+0.056, +0.099] | **65.3%** | **Yes** |
| **Risk + liquidity** | the above + turnover_20, amihud_20, zero_ret_share_20 | **+0.0286** | **1.75** | 0.22 | 59.2% | [+0.008, +0.051] | **24.5%** | **No** |

### (c) Return level

Ridge gross period returns on the low-volatility portfolio's gross returns and the
equal-weight universe return, same policy for both:

| Policy | Periods | Ridge net % | Low-vol net % | Model | Alpha / period | *t* | Low-vol β | Universe β | R² | Alpha annualised |
|---|---|---|---|---|---|---|---|---|---|---|
| Control 20/15 | 66 | +1.27 | **−5.18** | 1-factor | +0.0089 | **+2.15** | 1.041 | — | 0.558 | **+11.26%** |
| Control 20/15 | 66 | | | 2-factor | +0.0076 | **+2.03** | 0.538 | 0.408 | 0.644 | **+9.57%** |
| Best 60/45 | 22 | +5.27 | +1.35 | 1-factor | +0.0113 | +0.96 | 1.410 | — | 0.806 | +4.59% |
| Best 60/45 | 22 | | | 2-factor | +0.0095 | +0.82 | 1.113 | 0.246 | 0.822 | +3.85% |

### What this establishes

**The narrow null is rejected. The broad null is not.**

Ridge is **not merely** the low-volatility effect: 65% of its IC survives orthogonalisation to
the risk family, at *t* = 4.94, and that residual clears the Harvey–Liu–Zhu bar on its own.
At the return level there is significant gross alpha over low-volatility and the market at the
control policy (*t* = 2.03 two-factor, +9.57% annualised).

But add the liquidity family and **only 24.5% of the IC remains, at *t* = 1.75** — which fails
*t* = 2, let alone the *t* = 3 multiple-testing bar. **Roughly three quarters of ridge's
forecast is attributable to the risk and liquidity premia jointly**, and what is left is not
statistically distinguishable from zero on this sample. §7 saw this coming: the two largest
coefficients were `r_range_20` at −0.110 and `r_turnover_20` at −0.079 — one from each family.

**This closes the loop with the literature, and it explains the economics.** The edge is
substantially an *illiquidity premium*: inside a universe already filtered to ADV ≥ 5M BDT,
ridge tilts toward the lower-turnover, narrower-range names. That is precisely Avramov, Cheng
& Metzker (2023) — literature pack **L15**, flagged in the October pack as the single most
important paper for this thesis — which finds machine-learning profits concentrated in
hard-to-arbitrage stocks and considerably attenuated by economic restrictions and reasonable
trading costs. §4 and §10 are the DSE instance of exactly that: you cannot harvest an
illiquidity premium while paying 1.30% round trip at 69–80% turnover. **The thing that
generates the edge is the thing that makes it unharvestable.**

Two caveats remain (a third, on the censoring indicator, is resolved in §11b below).

1. **The 60/45 return-level alphas are not significant** (*t* = 0.82–0.96) because 22 periods
   has no power. Only the control-policy regression carries weight, and its alpha is a *gross*
   alpha — net of costs the strategy still returns 1.27%.
2. **The low-volatility rule is not an investable alternative.** Traded as a top-15 book under
   the control policy it returns **−5.18% net**. Its IC of +0.097 is only 0.02 below ridge's
   and it loses money. A third instance of the same lesson: forecast quality and economic
   value are different objects.

### 11b. Is the liquidity attribution really the censoring artefact? No — the opposite

`r_zero_ret_share_20` sits in the liquidity control set and is partly a censoring indicator
during the 2022–24 price floor, so the liquidity attribution above could in principle have been
the floor artefact of §8 wearing a liquidity label. Re-run on the **pre-floor era only**
(development data through 2021-12-31: 247,065 rows, 1,897 dates, 5 folds wf_2017–wf_2021,
46 independent periods), which excludes the floor entirely:

| | Full development era | **Pre-floor era (≤ 2021)** |
|---|---|---|
| Ridge raw mean IC | +0.1167 | **+0.0906** |
| Low-volatility rule mean IC | +0.0970 | +0.0743 |
| IC-series correlation | 0.855 | 0.862 |
| Forecast-level alpha over low-vol | +0.0441 (*t* = 4.16) | +0.0384 (*t* = 3.28) |
| Residual IC, **risk** controls | +0.0763 (*t* = 4.94), retains 65.3% | **+0.0616 (*t* = 3.67), retains 68.0%** |
| Residual IC, **risk + liquidity** | +0.0286 (*t* = 1.75), retains 24.5% | **+0.0139 (*t* = 0.76), retains 15.3%** |
| Bootstrap CI, risk + liquidity | [+0.008, +0.051] | **[−0.011, +0.038] — spans zero** |

**The liquidity attribution is not an artefact. Excluding the floor makes it stronger.** With
the price-control period removed, only **15.3%** of ridge's IC survives the risk-and-liquidity
controls — down from 24.5% — and the residual is now squarely indistinguishable from zero
(*t* = 0.76, bootstrap CI spanning zero). The censoring concern is resolved in the direction
that strengthens §11's conclusion rather than weakening it.

Two further things fall out of this run.

**§8's prediction is confirmed quantitatively.** §8 argued the headline +0.1167 was inflated by
the price-control era and that "+0.09 to +0.10 is the number that should be carried forward."
The clean-era measurement is **+0.0906**. Use that figure, not +0.1167, in anything written up.

**The orthogonal residual is nil in the clean era.** In the full sample it was +0.0286 at
*t* = 1.75 — weak but positive. Pre-floor it is +0.0139 at *t* = 0.76. So the correct statement
is not "three quarters of the edge is risk and liquidity" but, on the clean era,
**essentially all of it is**: after controlling for the two factor families there is no
measurable forecasting skill left.

Pre-floor return level, for completeness: control policy two-factor alpha +10.62% annualised at
*t* = 1.71 (46 periods, weaker than the full era's 2.03); the 60/45 policy gives +1.34% at
*t* = 0.20 on 15 periods, which is no evidence either way. Ridge nets 1.63% at the control
policy and 6.40% at 60/45 — the latter now within reach of equal-weight buy-and-hold's 6.77%,
but on 15 rebalances and still short of it.

The ledger now stands at **42 trials**: four attribution regressions on the full era (run twice
as the control sets were extended) plus two on the pre-floor era. No forecaster was fitted
beyond re-executing the declared Phase 1 configuration.

---

## 12. What to do next

**Do not build Phase 2.** The gate says so and the evidence is consistent: three teachers and
a distilled student sitting on a function class already losing to ridge cannot be justified,
and at 66 independent out-of-sample periods the difference could not be measured even if it
existed.

§10 closed the turnover question and §11 closed the attribution question. Together they have
turned a bare null into a mechanism, and the mechanism is the contribution.

**Write it up. The thesis chapter is complete and the story is now causal, not just negative:**

> On the DSE cross-section, a linear model on 14 ranked features generates a genuine
> out-of-sample forecast — **mean IC +0.0906 in the clean pre-floor era** (+0.1167 over the
> full sample, inflated by 18 months of administrative price control), verified non-leaking by
> a label permutation that drives it to −0.0036. **After controlling for the low-volatility and
> illiquidity premia, essentially nothing is left: the orthogonal residual is +0.0139 at
> *t* = 0.76 with a bootstrap interval spanning zero.** Because the edge is substantially an
> illiquidity premium, it cannot be harvested — the names that carry it are the names that cost
> most to trade. Gross 11.96% becomes net 1.27% at 79% turnover, and the best of six
> pre-declared lower-turnover policies recovers only 5.27% with a negative Sharpe, still below
> equal-weight buy-and-hold's 6.77%. Non-linearity does not help: LightGBM loses to ridge in
> six of seven years and to a one-line low-volatility rule.

That replicates Sikder (2026) on roughly ten times the cross-section with a cross-sectional
ranking objective he did not test, instantiates Avramov, Cheng & Metzker (2023) on a frontier
market, and reproduces Fischer & Krauss (2018) on DSE. It is a stronger result than the Gate 1
failure alone, because it says *why*.

Still open, in order of value:

1. **Discharge the rest of §9 before publishing.** The CPCV/PBO check and the dead
   market-state features were discharged on 2026-12-05
   ([Phase 1d](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md)); neither changed the conclusion, as
   expected. Still owed: the paired ridge-versus-rule test (the statistic is implemented in
   `metrics.paired_ic_test`, the orchestration is not wired) and the survivorship bound,
   which is blocked on how to use a 1999–2025 file that `load_panel()` rejects for duplicate
   keys. Both are the kind of thing a defence asks about.
2. **Phase 3, censored-label distillation.** Still open under the gate, and still the only path
   that could change the forecast rather than the policy. §11b has weakened its prospects
   sharply, though: in the clean pre-floor era there is **no** orthogonal forecasting skill left
   to recover (+0.0139 at *t* = 0.76), so label repair has almost nothing to add on top of two
   known factor exposures. Its expected outcome is a null. Still worth one CPU-hour to record,
   but it is no longer the interesting branch.

The holdout remains untouched. It should stay that way until one of the above changes the
conclusion — on present evidence there is nothing left that the holdout would adjudicate.
