# Experiment matrix, roadmap and ablation plan

**Status: plan only. Nothing has been run.** Covers brief deliverables 7 (roadmap) and 8
(ablation plan), and revises the brief's §16 matrix and §21 staging.

Read `DSE_DISTILLATION_RESEARCH.md` §6 first. The single fact that shapes this document:
the panel contains **127 independent 20-session periods**, so a detectable effect needs
|ΔIC| ≥ 0.034, and every experiment is a trial charged against a Deflated Sharpe Ratio.

---

## 1. Why the brief's 12-cell matrix is cut to 7

| Brief cell | Disposition | Reason |
|---|---|---|
| E0 Existing Random Forest | **Deleted** | It does not exist. No ML code, no ML dependency anywhere in the repository (research §2.1) |
| E1 Momentum baseline | **Kept, split** → E1b, E1c | Cross-sectional momentum has *negative* IC on DSE, so the baseline must be run in both signs or it is a straw man (research §5/RQ1) |
| E2 Best individual tree model | **Kept as E2a/E2b** → the gate | This is the experiment that decides whether anything else gets built |
| E3 Best individual temporal model | **Cut to Phase 5, probably never** | Sikder's LSTM did not beat naive on DSE; TIPS (KDD 2026) reports that scale does not help; no GPU; no power to detect a gain |
| E4 Static teacher ensemble | **Kept — and promoted to the comparison that matters** | The distillation literature mostly omits it (paper list D10). Gate 2 is defined against it |
| E5 Student, direct labels only | **Kept, mandatory** | Without it, "the student beat the teacher" is uninterpretable (Furlanello et al. 2018) |
| E6 Student, hard teacher labels | **Deleted as specified; repurposed** | Hard-label distillation on a *ranking* target is just relabelling with a noisier label. The slot is reused for `E6-ctrl`, the Phase-3 hard negative |
| E7 Student, probability distillation | **Kept** | The actual distillation experiment |
| E8 Student, real + soft teachers | **Merged into E7** via `λ_kd ∈ {0, 0.3, 0.6}` | `λ_kd = 0` *is* E5 and `λ_kd = 1` is pure soft; one parameter spans the brief's E6/E7/E8. Three trials instead of three experiments |
| E9 Regime-conditioned distillation | **Cut to Phase 5** | Already a published DSE null (research §4); signs are regime-stable so conditioning mostly rescales (research §5/RQ3) |
| E10 Teacher-disagreement features | **Deleted as a forecasting experiment; kept in the policy** | corr(disagreement, realised IC) = **−0.002** (research §5/RQ4). There is nothing to add as a feature |
| E11 Adaptive teacher weighting | **Cut to Phase 5** | Requires a leakage-safe reliability estimator for a gain research §5/RQ3 bounds as small |
| E12 Adaptive student | **Deleted** | Research §5/RQ6: DSE's breaks have published dates; adaptation adds overfitting surface, not adaptivity |
| — | **Added: E8 censored-label distillation** | The novel branch (research §9). The only configuration where distillation does something an ensemble cannot |

Result: **7 live cells plus 2 mandatory controls**, in three gated phases, inside ~8 CPU-hours.

---

## 2. The matrix

| ID | Experiment | Question it answers | Status | Phase | Trials |
|---|---|---|---|---|---|
| **E1a** | Zero-signal (random within-date rank) | Is the harness correct? IC must be 0 ± 2 SE | **Mandatory** | 1 | 1 |
| **E1b** | Low-volatility rank rule | Does the single strongest measured signal, run properly on 128–258 names, beat the 10-name `defensive_low_volatility` result? | **Mandatory** | 1 | 1 |
| **E1c** | Cross-sectional momentum, both signs | Is the repository's −67.6% drawdown explained by a sign error? | **Mandatory** | 1 | 2 |
| **E2a** | Ridge on ranked features | Does a linear combination of three feature families beat the best single signal? | **Mandatory** | 1 | ≤4 |
| **E2b** | LightGBM LambdaRank | **Does non-linearity buy anything on DSE?** ◄ GATE 1 | **Mandatory** | 1 | ≤8 |
| **E4** | Static shrunk ensemble of 3 teachers | Does combining the three measured axes beat the best single model? | Gated on 1 | 2 | ≤3 |
| **E5** | Direct student, real labels only, matched regularisation | The control that makes E7 interpretable | **Mandatory if Phase 2 runs** | 2 | ≤3 |
| **E7** | Distilled student, `λ_kd ∈ {0, 0.3, 0.6}` | **Does distillation beat the ensemble it distils?** ◄ GATE 2 | Gated on 1 | 2 | 3 |
| **E6-ctrl** | Student with censored observations dropped | Phase-3 hard negative | **Mandatory if Phase 3 runs** | 3 | 1 |
| **E8** | Censored-label distillation under privileged information | **Does repairing ~25% censored labels improve out-of-sample ranking?** ◄ GATE 3 | Gated on 1 | 3 | ≤6 |
| ~~E3~~ | Temporal teacher (GRU/TCN) | Does sequence modelling add value? | **Cancelled unless Gate 1 passes by ≥ 2× margin** | 5 | — |
| ~~E9~~ | Regime-conditioned distillation | Does conditional knowledge help? | **Cancelled unless Gate 2 passes** | 5 | — |
| ~~E11~~ | Adaptive teacher weighting | Does past reliability help? | **Cancelled unless E9 runs and passes** | 5 | — |

**Mandatory: E1a, E1b, E1c, E2a, E2b** — and, conditionally, E5 and E6-ctrl whenever their
phase runs. **Optional: E4, E7, E8.** **Redundant and cut: E0, E6-as-specified, E10, E12.**
**Cancel on a negative earlier result: E3, E9, E11.**

---

## 3. Gates

Every gate is evaluated on **walk-forward validation at h = 5** (533 independent periods, so
the *t* = 2 bar is ≈ 0.016 and the comparison is actually powered), then confirmed at h = 20
before any holdout evaluation.

### GATE 1 — after Phase 1

```
PASS  if   IC(E2b) − IC(E2a) ≥ 0.034    AND   IC(E2b) > IC(E1b)
           AND E1a IC indistinguishable from zero
           AND net-of-cost top-decile spread of the best Phase-1 model > 0
```

> **RESULT, 2026-11-29: FAILED at both horizons.** h=5: LightGBM − ridge = −0.021 (needed
> +0.016). h=20: −0.038 (needed +0.034), and LightGBM also lost to the low-volatility rule by
> 0.018. The harness clause passed (zero-signal *t* = −0.12). **Phase 2 does not run.**
> Full results: `DSE_DISTILLATION_PHASE1_RESULTS.md`.

- **Pass** → Phase 2 and Phase 3 both unlock.
- **Fail on the first clause only** (linear is as good as non-linear) → **skip Phase 2
  entirely**; Phase 3 may still run, because label repair is a different mechanism from
  function-class capacity. Report the null: *no evidence of exploitable non-linearity in the
  DSE cross-section.*
- **Fail on the second clause** (nothing beats the low-volatility rule) → **stop the whole
  programme.** The honest conclusion is that the DSE cross-section carries one factor and a
  rule captures it. That is a thesis.
- **Fail on the fourth clause** (no model survives costs) → stop, and report it as the
  economic finding. This replicates `README.md`'s existing result on a 48× larger universe and
  replicates Sikder (2026) with a cross-sectional objective he did not test.

### GATE 2 — after Phase 2

```
PASS  if   IC(E7) − max( IC(E4), IC(E5) ) ≥ 0.034
           AND the advantage survives era stratification (not confined to E_floor)
```

Fail → report the null. **This is a publishable result**, because it is the comparison the
multi-teacher time-series literature has largely not run (paper list D10): distilled student
versus the ensemble it distils, on the same information budget, with out-of-fold teacher
predictions.

### GATE 3 — after Phase 3

```
PASS  if   IC(E8) − IC(E6-ctrl) ≥ 0.034
           AND the privileged shuffle test removes the entire advantage
           AND the advantage is present in E_pre and E_recover, not only E_floor
```

The third clause is the important one. An advantage confined to `E_floor` is a model of an
18-month regulatory episode, not a forecasting result.

---

## 4. Roadmap

### Phase 0 — Pipeline (no models)

| | |
|---|---|
| **Objective** | A leakage-safe cross-sectional feature/label/split/evaluation pipeline. This does not exist today (research §2.2) |
| **Deliverables** | `backend/app/research/distillation/` Layers 0–3 and 7; the 14 tests in architecture §5 |
| **Pass** | All tests green; `E1b` reproduces mean IC ≈ **+0.099** at h = 20 on the development era, independently re-deriving a number measured outside the pipeline; `E1c` reproduces ≈ **+0.058** reversed |
| **Fail** | Any leakage test red → fix before fitting anything. A pipeline that leaks makes every later number meaningless |
| **Compute** | One-off build. Runtime < 10 min |
| **Decision** | Hard stop until green |

### Phase 1 — Baselines and the one real question

| | |
|---|---|
| **Objective** | Is there an exploitable, cost-surviving cross-sectional signal on DSE, and does non-linearity help? |
| **Experiments** | E1a, E1b, E1c, E2a, E2b |
| **Models** | Random rank; low-vol rule; XS-momentum rule (both signs); ridge; LightGBM LambdaRank |
| **Dataset** | Adjusted panel, ADV ≥ 5M BDT, development era only |
| **Metrics** | IC, ICIR, *t* on `n_eff`; top-decile spread; net Sharpe at the existing fee/slippage grid; turnover; breakeven cost; DSR; block-bootstrap CIs; era strata; low-vol residual alpha |
| **Pass** | Gate 1 |
| **Fail** | Write up the null. This is the primary risk-adjusted outcome of the whole programme and it is a complete thesis |
| **Compute** | **< 1 CPU-hour**, 24 trials |
| **Decision** | Gate 1 |

### Phase 2 — Teachers, ensemble, distillation

| | |
|---|---|
| **Objective** | Does distillation beat the ensemble it distils? |
| **Experiments** | 3 teachers (T_risk, T_trend, T_rev), E4, E5, E7 |
| **Critical dependency** | Out-of-fold teacher predictions via the nested time-ordered scheme (protocol §4). Get this wrong and E7 wins by leakage |
| **Metrics** | As Phase 1, plus: teacher pairwise IC-series correlation (drop any pair > 0.8); student-teacher fidelity *and* generalization reported separately (Stanton et al. 2021); `λ_kd` sensitivity |
| **Pass** | Gate 2 |
| **Fail** | Report the null against the ensemble baseline — the gap in the literature |
| **Compute** | **~2 CPU-hours**, 24 trials |
| **Decision** | Gate 2. Failure cancels E9 and E11 permanently |

### Phase 3 — Censored-label distillation (the novel branch)

| | |
|---|---|
| **Objective** | Does repairing the ~25% of labels censored by circuit bands, zero-return days and the price floor improve out-of-sample ranking? |
| **Experiments** | E6-ctrl, E8 |
| **Models** | Privileged teacher `T*` (LightGBM on `x` + `z`); student (LightGBM LambdaRank on `x` only) |
| **Firewall** | Protocol §5, four rules, test-enforced |
| **Metrics** | As Phase 1, plus: imputation quality on held-out *uncensored* observations; share of training labels repaired; privileged shuffle test; era strata |
| **Pass** | Gate 3 |
| **Fail** | **Still a strong result.** If repairing a quarter of the labels does not help, the predictability is absent rather than obscured — which answers Sarwar et al.'s (2026) weak-form-inefficiency finding with an economic test |
| **Compute** | **~1 CPU-hour**, 12 trials |
| **Decision** | Gate 3. Independent of Gate 2 |

### Phase 4 — Robustness and write-up

| | |
|---|---|
| **Objective** | Make the surviving result defensible, or make the null precise |
| **Work** | The ablations in §5; CPCV on one configuration (protocol §6.4) → PBO; liquidity sensitivity at ADV ≥ 1M and ≥ 10M; full fee/slippage surface; **one** holdout evaluation per phase that passed its gate; model info sheet (Kapoor & Narayanan 2023 / L30); survivorship bound from the 1999–2025 delisting evidence |
| **Pass** | Holdout confirms the walk-forward direction and the DSR remains positive at the honest trial count |
| **Fail** | Report the holdout failure as the finding. Do not retry (protocol §7, rule 4) |
| **Compute** | **~3 CPU-hours** |

### Phase 5 — Cancelled unless earlier phases earn it

E3 (temporal teacher), E9 (regime-conditioned distillation), E11 (adaptive weighting). Each
requires GPU or materially more compute, each has either a published DSE null or a measured
ceiling against it, and none may begin before its predecessor passes. **The expected state of
this phase at thesis submission is: not run, with the reasons documented.** That is the correct
outcome, not a shortfall.

---

## 5. Ablation plan

Each row isolates one component. An ablation that moves IC by less than **0.034** has not
demonstrated that its component contributes — and saying so is the point of running it.

| ID | Ablation | Removes / varies | Isolates | Phase |
|---|---|---|---|---|
| **A1** | `λ_kd = 0` | All teacher knowledge | **Distillation itself.** This is E5, so it costs no extra trial | 2 |
| **A2** | Hard-label distillation | Soft teacher ranks → teacher's top-k binary labels | Soft vs. hard transfer | 2 |
| **A3** | Equal teacher weights (`γ = 1`) | Fitted weight component | Whether weight estimation adds anything at 127 periods | 2 |
| **A4** | Rolling instead of expanding window | Early training data | Non-stationarity vs. sample size — tests the §3.2 choice rather than assuming it | 1 |
| **A5** | Drop the risk feature family | Low-vol / range / downside deviation | How much of everything is the low-volatility effect. **Expected: most of it** | 1 |
| **A6** | Drop the trend family | Momentum / MA distance | Whether the negative-IC axis contributes after the risk family | 1 |
| **A7** | Drop the reversal family | 5d return / zero-return share / Amihud | The one axis independent of low volatility (IC-series corr −0.00) | 1 |
| **A8** | Remove `A_t` admin-state flag | Known-date regime indicator | Whether knowing about the floor helps at all | 1 |
| **A9** | Pool the floor era instead of stratifying | Era separation | How much a pooled number is distorted by 18 months of censored labels | 1 |
| **A10** | Remove censoring flags | `c_band`, `c_zero`, `c_lock` | Whether censoring awareness helps without label repair | 1 |
| **A11** | Listwise instead of pairwise ranking | LambdaRank → ListNet-style loss | Tests Poh et al.'s claim that financial data is too noisy for listwise, on DSE | 1 |
| **A12** | Direction classification instead of ranking | Rank target → binary up/down | Whether the ranking objective matters, or any supervised target would do | 1 |
| **A13** | Two teachers instead of three | Drop T_rev | Whether the independent axis is worth a teacher | 2 |
| **A14** | Four teachers (add a second booster) | Add CatBoost on all features | **Direct test of the brief's own rule 3**: does algorithmic diversity add an information axis? Expected: no | 2 |
| **A15** | Disagreement in the loss | Confidence-weighted distillation | Confirms research §5/RQ4 inside the model, not just in the data | 2 |
| **A16** | No calibration | Isotonic / temperature step | Whether calibration matters once the policy threshold is applied | 2 |
| **A17** | Drop censored observations entirely | Label repair | Phase 3's hard negative = E6-ctrl | 3 |
| **A18** | Shuffle privileged targets | `T*`'s information content | **Leakage detector.** Any surviving edge invalidates Phase 3 | 3 |
| **A19** | Zero-cost run | Fees and slippage | Separates forecasting from economics, as `README.md` already does for the four existing strategies | 1, 2, 3 |
| **A20** | ADV ≥ 1M and ≥ 10M | Liquidity threshold | Liquidity illusion; the 2023 universe contraction from 232 to 128 names | 4 |

A1, A5, A17, A18 and A19 are **mandatory**. The rest run only in the phase that reached its
gate.

---

## 6. What gets reported regardless of outcome

Stated in advance so there is no decision to make later. The brief's rules 12–16 require it and
the existing `README.md` already models the behaviour.

1. **Every trial**, including abandoned and failed ones, with its cumulative count.
2. **Every gate failure**, with the margin by which it failed.
3. **Phases not run**, with the gate that stopped them.
4. **The standing null** — low-volatility residual alpha — for every headline result.
5. **Era-stratified results**, with `E_floor` always separate.
6. **The breakeven cost and breakeven risk-free rate** for every strategy, since the 8%
   risk-free rate remains an unverified placeholder (`KNOWN_LIMITATIONS.md`).
7. **The survivorship bound**, not a survivorship correction. No point-in-time index membership
   source exists (`README.md` open problem #3).
8. **Which comparisons were underpowered**, with the required effect size next to the observed
   one.

---

## 7. Expected outcome, stated before the fact

On present evidence — three predictive axes, one factor clearing *t* = 3, 127 independent
periods, a 1.30% round-trip cost assumption, a published DSE null from three weeks ago, and a
dependent variable that is a quarter censored — the most likely result is:

> **Gate 1 fails on its second clause.** A low-volatility rank rule is as good as LightGBM,
> most of the apparent edge is the emerging-market volatility effect, and nothing clears a
> Bangladeshi risk-free rate net of costs. Phases 2 and 3 do not run, or Phase 3 runs and
> reports that label repair does not create predictability that was absent.

That outcome costs **under two CPU-hours**, replicates Sikder (2026) on a panel roughly ten
times larger with a cross-sectional ranking objective he did not test, quantifies the
low-volatility effect on DSE for the first time at this scale, documents the floor period as a
label-censoring episode rather than a mislabelled regime, and is consistent with everything
this repository has already published about itself.

The alternative plan — six teachers, a gating network, a Transformer and adaptive learning —
costs weeks and most likely reaches the same conclusion with more machinery and less
statistical standing.

**Build the gate. Then let the data decide.**

---

## 8. Final disposition — programme closed 2026-11-29

Recorded so a later reader can tell a deliberate stop from an abandoned run.

| Cell | Status | Outcome |
|---|---|---|
| E1a zero-signal | **Run** | IC −0.0014, *t* = −0.12. Harness sane |
| E1b low-volatility rule | **Run** | IC +0.0970 (h=20). Traded as a book: **−5.18% net** |
| E1c momentum, both signs | **Run** | −0.0828 long / +0.0828 reversed. Cross-sectional momentum is reversal on DSE |
| E2a ridge | **Run** | **IC +0.1167** full era, **+0.0906** pre-floor. *t* = 5.70. Best model |
| E2b LightGBM LambdaRank | **Run** | IC +0.0785. Loses to ridge in 6 of 7 years and to E1b |
| **GATE 1** | **FAILED** | Both horizons. Clauses 2 and 3 failed; clause 1 passed |
| E4 static ensemble | **Not built** | Gate 1 |
| E5 direct student | **Not built** | Gate 1 |
| E7 distilled student | **Not built** | Gate 1 |
| E6-ctrl, E8 censored-label distillation | **Not built** | Gate 1 left it open, but Phase 1c closed the case: in the clean era there is no orthogonal forecasting skill left to recover (+0.0139, *t* = 0.76), so label repair has nothing to add on top of two known factor exposures |
| E3 temporal teacher | **Cancelled** | Gate 1 failed by a wide margin, let alone the 2× margin required |
| E9 regime-conditioned distillation | **Cancelled** | Gate 2 never reached |
| E11 adaptive teacher weighting | **Cancelled** | E9 never ran |

Phases added beyond the original plan, both forecaster-fixed:

| Phase | Cells | Outcome |
|---|---|---|
| **1b policy** | 6 (rebalance × hysteresis) | Turnover was the binding constraint. Net 1.27% → **5.27%**, cost drag 67.5% → 19.2%, but gross falls 11.96% → 8.27% and Sharpe stays negative. Still below buy-and-hold |
| **1c attribution** | 6 (2 control sets × 2 eras, plus return-level) | **The key result.** Risk controls leave 65–68% of IC; adding liquidity controls leaves **24.5% full era / 15.3% pre-floor**, the latter at *t* = 0.76 with a CI spanning zero |

**Trial ledger: 42** (24 phase1, 12 phase1b_policy, 6 phase1c_attribution), against a declared
Phase 1 budget of 24. Over budget by 18, every trial logged, and the Deflated Sharpe Ratio in
every report uses the full cumulative count. **Holdout evaluations: 0** — the holdout was never
read, and on present evidence there is nothing left for it to adjudicate.

The ablation plan in §5 is **largely not run**. A1 and A19 were covered incidentally (E5 was
never built, and §10's cost surface serves A19); the feature-family drops A5–A7, the
listwise/pairwise comparison A11 and the direction-versus-ranking comparison A12 remain
undone and would each need a declared budget extension. Phase 1c's orthogonalisation is a
stronger version of A5 and supersedes it.
