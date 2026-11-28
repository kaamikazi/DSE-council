# Proposed architecture and implementation specification

**Status: specification only. Nothing here is implemented.** Read
`DSE_DISTILLATION_RESEARCH.md` first — it contains the evidence for every design choice below,
and the gates that decide whether the later phases are built at all.

Covers brief deliverables 4 (architecture), 5 (mathematical formulation) and 11
(implementation-ready specification).

---

## 1. Design principles, derived from the audit

Five measurements govern this architecture. They are not preferences.

1. **Three predictive axes, not six** (research §5/RQ1) → at most three teachers, one per
   family, and only after the Phase 1 gate.
2. **127 independent 20-session periods** (research §6) → every added component must be
   detectable at |ΔIC| ≥ 0.034 or it cannot be evaluated, so components are added one at a
   time behind gates.
3. **~25% of labels are censored by circuit bands, zero-return days and the 2022–24 floor**
   (research §3.3, §3.6) → censoring is modelled explicitly, and it is the one place
   distillation earns its keep.
4. **Volatility-based regime detection labels the floor period "calm"** (research §3.3;
   confirmed by Sikder 2026) → no learned regime detector. A known-date administrative-state
   indicator instead.
5. **Signal disagreement has correlation −0.002 with realised IC** (research §5/RQ4) →
   disagreement enters the decision policy as a volatility proxy and nowhere else.

**Separation of concerns is enforced structurally.** Forecasting produces a score.
The decision policy turns scores into positions. The execution model turns positions into
fills. Each is measured independently, so a change in net return can always be attributed to
one of the three. This is the brief's §19 requirement and it is the main reason the existing
single-symbol `backtesting/engine.py` cannot be reused unchanged (research §2.2).

---

## 2. System architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 0 — DATA                                                               │
│                                                                              │
│  Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv                    │
│    1,080,313 rows · 482 equities + 4 index codes · 3,173 sessions            │
│    2012-10-01 → 2026-01-22 · 0 duplicate keys · 0 nulls                      │
│         │                                                                    │
│         ├── …Unadjusted_2012_to_2026.csv   → corporate-action detector only  │
│         ├── Mendeley_DSEX_…Adjusted.csv    → market-state features           │
│         └── …1999_to_2025_Adjustment_Unknown.csv → delisting bound only       │
│              (68,739 duplicate keys — NOT a research input)                  │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 1 — CALENDAR, UNIVERSE AND CENSORING                                   │
│                                                                              │
│  trading calendar  ─ 3,173 sessions; the 2020-03-25 → 2020-05-31 closure     │
│                      is an explicit break; no label may span it              │
│  universe gate     ─ 20d ADV ≥ 5M BDT · close ≥ 10 BDT · ≥250 prior          │
│                      sessions · next bar exists · not band-locked today      │
│  censoring flags   ─ c_band (|r| within 0.2pp of the price-tier limit)       │
│                      c_zero (r = 0 exactly) · c_lock (high = low)            │
│  admin state A_t   ─ KNOWN-DATE indicator: normal / closure / floor /        │
│                      floor-unwind. NOT estimated. NOT an HMM.                │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 2 — FEATURES (≈15, three families; strictly point-in-time)             │
│                                                                              │
│   TREND            REVERSAL / MICROSTRUCTURE      RISK                       │
│   mom_20           ret_5                          vol_20                     │
│   mom_60           zero_ret_share_20              vol_60                     │
│   mom_120          amihud_20                      range_20                   │
│   ma50_dist        turnover_rank_20               downside_dev_20            │
│                                                                              │
│   + c_band, c_zero (own censoring history)  + A_t  + market-state (DSEX)     │
│                                                                              │
│   Cross-sectional percentile rank within each date. No global scaler.        │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3 — LABELS                                                             │
│                                                                              │
│  primary    y^rank_{i,t}  = cross-sectional rank of 20-session fwd return    │
│  selection  y^rank5_{i,t} = same at 5 sessions   (4× the power — research §6)│
│  auxiliary  y^vol_{i,t}   = realised 20-session forward volatility           │
│  censored observations are FLAGGED, not dropped, and are excluded from        │
│  scoring. Phase 3 replaces their target (§5 below).                          │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌─────────────────────────── PHASE 1 (BUILD NOW) ─────────────────────────────┐
│                                                                              │
│  E1a zero-signal │ E1b low-vol rank rule │ E1c reversed XS momentum          │
│  E2a ridge on ranked features            │ E2b LightGBM LambdaRank           │
│                                                                              │
│                      ══════ GATE 1 ══════                                    │
│        E2b − E2a ≥ 0.034 IC (t=2) at h=5  AND  E2b > E1b                     │
│        FAIL → STOP. Write up the null. Build no teachers.                    │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼ (only if GATE 1 passes)
┌─────────────────────────── PHASE 2 (GATED) ─────────────────────────────────┐
│                                                                              │
│  THREE teachers, one per measured axis — no more:                            │
│    T_risk   LightGBM on risk features        (strongest axis, IC +0.099)     │
│    T_trend  LightGBM on trend features       (negative-IC axis)              │
│    T_rev    rule: 5d reversal rank           (the one independent axis)      │
│                                                                              │
│  E4 static ensemble: shrunk rank-average  ◄── THE BASELINE THAT MATTERS      │
│  E5 direct student  : same model, real labels only, matched regularisation   │
│  E7 distilled student: soft rank targets from the teachers                   │
│                                                                              │
│         E7 is compared against E4 AND E5, never against E2a alone.           │
│                      ══════ GATE 2 ══════                                    │
│        E7 − max(E4, E5) ≥ 0.034 IC  → distillation has a real effect         │
│        FAIL → report the null. This is a publishable result (research §7).    │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼ (independent of GATE 2 — this is the novel branch)
┌──────────────── PHASE 3 (GATED ON GATE 1 ONLY) ─────────────────────────────┐
│                                                                              │
│  CENSORED-LABEL DISTILLATION UNDER PRIVILEGED INFORMATION                    │
│                                                                              │
│   privileged teacher T* ── sees x_{i,t} PLUS privileged z_{i,t}:             │
│        · the post-release uncensored path                                     │
│        · the contemporaneous response of uncensored peers                     │
│        · the censoring indicator and its duration                            │
│     job: estimate the LATENT return on censored observations                  │
│         │                                                                    │
│         │   ┌─────────── LEAKAGE FIREWALL (protocol §5) ───────────┐          │
│         │   │ T* refitted inside every training fold               │          │
│         │   │ T* look-ahead terminates before the purge boundary   │          │
│         │   │ T* output used as a TARGET only, never a feature     │          │
│         │   │ T* never applied to validation or test observations  │          │
│         │   └─────────────────────────────────────────────────────┘          │
│         ▼                                                                    │
│   student S ── point-in-time features only; trained on realised labels for   │
│                uncensored observations and T*'s latent estimates for          │
│                censored ones                                                  │
│                                                                              │
│   E6-ctrl (mandatory hard negative): student trained with censored            │
│            observations DROPPED. If E8 does not beat this, nothing happened.  │
│                      ══════ GATE 3 ══════                                    │
│        E8 − E6-ctrl ≥ 0.034 IC, and the shuffle test shows no leakage         │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 4 — CALIBRATION   isotonic / temperature, fitted INSIDE the training    │
│                         fold, behind the purge boundary (Guo et al. 2017)     │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 5 — DECISION POLICY (measured separately from the forecast)            │
│                                                                              │
│  inputs : calibrated score ŝ · predicted vol σ̂ · teacher disagreement d     │
│           (volatility proxy ONLY) · ADV · A_t · current holdings             │
│  rules  : edge must exceed 2 × round-trip cost · top-k by score · equal or   │
│           inverse-vol weights · max 10% per name · max 5% of 20d ADV ·       │
│           ABSTAIN when A_t ∈ {closure, floor} or when ADV filter fails ·     │
│           20-session rebalance · no new entry at a band-locked price         │
│  output : BUY / HOLD / SELL / ABSTAIN                                        │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 6 — EXECUTION (reuse existing assumptions verbatim)                    │
│   next-open fills · fee 0.40% · slippage 0.25% · 5% participation cap ·      │
│   integer lots · tick ladder · circuit bands · 1,000,000 BDT capital         │
└────────────────────────────────┬─────────────────────────────────────────────┘
                                 ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 7 — EVALUATION                                                         │
│   forecast : IC · ICIR · top-decile spread · Brier / log-loss if probabilistic│
│   economic : net Sharpe · Sortino · max DD · Calmar · turnover · breakeven   │
│              cost · DSR with honest trial count · block-bootstrap CIs        │
│   attribution : residual alpha after regressing on a low-vol decile          │
│                 portfolio ◄── the null from research §5/RQ1                  │
│   stratified : by era (pre-floor / floor / post-floor), by year, by liquidity│
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Mathematical formulation

Notation. Sessions indexed `t = 1 … T` (T = 3,173). Eligible universe on session `t` is
`U_t` with `N_t = |U_t|` (median 149 under the ADV ≥ 5M filter in the development era).
Horizon `h ∈ {5, 20}`.

### 3.1 Features and labels

Raw feature vector `x̃_{i,t} ∈ R^p`, `p ≈ 15`, each component a function of information
available at the close of session `t` only. Cross-sectional rank transform:

```
x_{i,t}^{(j)} = ( rank_{k ∈ U_t} x̃_{k,t}^{(j)} − 1 ) / ( N_t − 1 )   ∈ [0, 1]
```

Ranking within date is what removes the need for a global scaler and therefore removes an
entire class of normalisation leakage (protocol §2, L5). It also makes the features invariant
to the market-wide volatility collapse of 2023.

Forward return and its cross-sectional rank label:

```
r_{i,t→t+h} = P_{i,t+h} / P_{i,t} − 1
y_{i,t}     = ( rank_{k ∈ U_t} r_{k,t→t+h} − 1 ) / ( N_t − 1 )
```

`y_{i,t}` is defined only if sessions `t … t+h` contain no market closure and the bar at
`t+h` exists for `i` (research §3.4: 239 of 482 tickers have >60 internal missing sessions).

### 3.2 Censoring

Let `B(P)` be DSE's published circuit limit at price level `P` — a step function; the data
shows mass at 2%, 5% and 10% tiers (research §3.6). Define

```
c_{i,t} = 1  if  | r_{i,t−1→t} | ≥ B(P_{i,t−1}) − ε   (ε = 0.002, i.e. 0.2pp)
          or  r_{i,t−1→t} = 0  exactly
          or  High_{i,t} = Low_{i,t}
          else 0
```

and the known-date administrative state

```
A_t ∈ { normal, closure, floor, floor_unwind }
```

set from published regulatory dates, **not estimated**. `A_t = closure` for
2020-03-25 → 2020-05-31; `A_t = floor` from the July-2022 imposition; `A_t = floor_unwind`
through the staged removals into early 2024. Research §3.3 shows why this must be exogenous:
realised volatility *fell* during the floor, so any variance-based state estimator assigns it
the calm state.

The observed label relates to a latent label `y*` by

```
y_{i,t} = y*_{i,t}        if the forward window is uncensored
          censored(y*)    if c_{i,s} = 1 for a material share of s ∈ (t, t+h]
```

Phase 1 and 2 simply flag and exclude censored observations from scoring. Phase 3 models
`y*` (§3.6).

### 3.3 Phase 1 — single ranker

LightGBM with a pairwise ranking objective (LambdaRank), one *query group* per session, which
is the construction that makes "rank within date" the actual training objective:

```
L_rank(θ) = Σ_t Σ_{(i,j) ∈ P_t}  |ΔNDCG_{ij}|  ·  log( 1 + exp( −σ ( f_θ(x_{i,t}) − f_θ(x_{j,t}) ) ) )
```

`P_t = { (i,j) : y_{i,t} > y_{j,t} }`, both uncensored. Pairwise rather than listwise on Poh
et al.'s (JFDS 2021) finding that financial data is too noisy for listwise structural
learning — and that choice is **E2b-alt**, an ablation, not an assumption.

Ridge control E2a:

```
θ̂ = argmin_θ  Σ_{i,t} ( y_{i,t} − θ' x_{i,t} )²  +  λ ‖θ‖²
```

### 3.4 Phase 2 — teachers, static ensemble, distilled student

Three teachers, one per measured axis:

```
T_risk  : f_risk (x^risk_{i,t})      LightGBM, risk features
T_trend : f_trend(x^trend_{i,t})     LightGBM, trend features
T_rev   : f_rev  (x^rev_{i,t})       deterministic rule, 5-session reversal rank
```

Each emits a within-date normalised score `s^m_{i,t} ∈ [0,1]`, `m ∈ {risk, trend, rev}`.

**E4, the static ensemble that is the real baseline.** Shrunk weights estimated on the
training fold only:

```
w^m = (1 − γ) · ŵ^m_train  +  γ / M ,        γ = 0.5,  M = 3
s^ens_{i,t} = Σ_m w^m s^m_{i,t}
```

`γ = 0.5` is pre-declared, not tuned: with 127 independent periods, estimated weights are
noise-dominated, so half-shrinkage toward equal weighting is the defensible default. Tuning
`γ` would consume trials for a parameter the data cannot resolve.

**E7, the distilled student.** Teacher scores enter as a *soft target*, which requires
out-of-fold teacher predictions (protocol §4) — this is the step where most distillation
pipelines leak:

```
q_{i,t} = Σ_m w^m s̃^m_{i,t}            s̃ = OUT-OF-FOLD teacher score
```

Student objective:

```
L_S(φ) = λ_real · L_rank( g_φ(x), y )              ← real outcomes
       + λ_kd   · L_rank( g_φ(x), q )              ← teacher knowledge, as a ranking target
       + λ_risk · Σ_{i,t} ( ĥ_φ(x_{i,t}) − y^vol_{i,t} )²    ← auxiliary risk head
```

with `λ_real + λ_kd = 1` and `λ_risk` fixed at 0.1. **`λ_kd` takes exactly three pre-declared
values, {0, 0.3, 0.6}**, selected on the validation fold only, never on the holdout. Three
values, not a grid: each is a trial and the trial budget is 24 for the whole phase
(research §6).

Note what is deliberately absent: no KL term, no temperature `τ`, no confidence weighting, no
representation-matching loss. Rank targets have no probability simplex, so KL and temperature
have nothing to act on; a tabular-distillation preprint (paper list D10) reports precisely that
machinery adding no measurable benefit to a gradient-boosted student. And trees and networks
share no representation space (brief §9, Target F) — output-level transfer only.

**Why E7 must be compared against E4 and E5, not E2a.** `q` is a weighted teacher consensus,
so a student fitted to `q` approximates the ensemble. If E7 beats E2a but not E4, distillation
has reproduced an ensemble at twice the complexity. That is the comparison the literature
usually omits (paper list D10) and the reason Gate 2 is specified as `E7 − max(E4, E5)`.

### 3.5 Teacher weights without leakage

Regime-conditional weights are **not** built (research §5/RQ3, §4). If they are ever
revisited, the only admissible form conditions on information strictly prior to `t` and shrinks
hard:

```
ŵ^m_t ∝ (1 − γ) · ICbar^m_{[t−L, t−h−e]}  +  γ/M
```

The upper limit `t − h − e` — not `t` — is the whole point: a weight at `t` may not use any
outcome whose label window has not fully closed and cleared the embargo `e`. Using
`ICbar` through `t` is the leak the brief's §11 warns about, and it is the easiest one in this
whole programme to introduce by accident.

### 3.6 Phase 3 — censored-label distillation (the novel branch)

Privileged information available only to the teacher:

```
z_{i,t} = ( post-release path P_{i,t+h+1 … t+h+k} ,
            contemporaneous returns of uncensored peers in the same price tier ,
            c_{i,t … t+h} and the run length of censoring )
```

Privileged teacher, fitted inside the training fold only:

```
ŷ*_{i,t} = T*( x_{i,t} , z_{i,t} ) ,   trained on UNCENSORED observations
                                        to predict y, then APPLIED to censored ones
```

Training `T*` on uncensored observations and applying it to censored ones is what makes it an
imputation model rather than a look-ahead oracle: it never learns from a censored label.

Student target:

```
ỹ_{i,t} = (1 − c_{i,t}) · y_{i,t}  +  c_{i,t} · ŷ*_{i,t}
L_S(φ)  = L_rank( g_φ(x_{i,t}) , rank_t( ỹ_{i,t} ) )
```

This is generalized distillation in the sense of Lopez-Paz et al. (ICLR 2016): the teacher's
advantage is *information*, not capacity, and the student is structurally unable to acquire it
any other way. A static ensemble of point-in-time models cannot recover `y*` because none of
its members observed it. **That asymmetry is the entire scientific claim of this branch**, and
it is why Phase 3 survives even if Gate 2 fails.

### 3.7 Decision policy

```
ê_{i,t} = calibrated expected 20-session excess return from ŝ_{i,t}
κ       = round-trip cost = 2 × (0.0040 + 0.0025) = 0.0130

ACTION_{i,t} =
  ABSTAIN   if A_t ∈ {closure, floor}  or  ADV20_{i,t} < 5e6  or  c_{i,t} = 1
  BUY       if ê_{i,t} ≥ 2κ  and  rank(ŝ_{i,t}) ≤ k  and  risk limits clear
  SELL      if held and ( rank(ŝ_{i,t}) > 2k  or  ê_{i,t} < κ )
  HOLD      otherwise

weight_{i,t} = min( 1/k ,  0.10 ,  0.05 · ADV20_{i,t} / capital ,  τ_target / σ̂_{i,t} )
```

`2κ` not `κ`: requiring twice the cost as the minimum edge is the cost-aware threshold idea
from the walk-forward BTC study (literature pack L19), used here as a pre-declared constant
rather than a tuned parameter. `k = 15` pre-declared. Disagreement `d_{i,t}` enters only
through `σ̂`, consistent with research §5/RQ4.

---

## 4. Components and interfaces

Proposed location: a new package `backend/app/research/distillation/`. **No existing module is
modified.** Pure functions, explicit contracts, no I/O inside computation.

| Module | Responsibility | Input → Output |
|---|---|---|
| `dataset.py` | Load and validate the adjusted panel; assert zero duplicate keys, zero nulls, 3,173 sessions; emit a SHA-256 | `path → PanelFrame`, `DatasetManifest` |
| `calendar.py` | Trading calendar; closure and holiday gaps; `label_window_valid(i, t, h)` | `PanelFrame → Calendar` |
| `censoring.py` | `B(P)` price-tier limit table; `c_band`, `c_zero`, `c_lock`; `A_t` from a **checked-in table of published regulatory dates** | `PanelFrame → CensorFrame` |
| `universe.py` | ADV / price / history / next-bar / not-locked gate | `PanelFrame, Calendar → UniverseFrame` |
| `features.py` | The ~15 features; cross-sectional rank transform; **asserts every feature's maximum lookahead is 0** | `PanelFrame, UniverseFrame → FeatureFrame` |
| `labels.py` | `y^rank`, `y^rank5`, `y^vol`; censoring flags; refuses labels spanning a closure | `PanelFrame, Calendar → LabelFrame` |
| `splits.py` | Purged expanding walk-forward; embargo; CPCV block generator; **the holdout boundary is a module constant** | `Calendar → list[Fold]` |
| `models/` | `ridge.py`, `lgbm_rank.py`, `rule_lowvol.py`, `rule_reversal.py`, `ensemble.py`, `student.py`, `privileged_teacher.py` — all behind one `Scorer` protocol | `fit(FeatureFrame, LabelFrame, Fold) → Scorer`; `Scorer.score(FeatureFrame) → ScoreFrame` |
| `oof.py` | Out-of-fold teacher prediction store; **refuses to serve a prediction for any observation inside the fold that produced it** | `Scorer, list[Fold] → OOFScoreFrame` |
| `calibrate.py` | Isotonic / temperature scaling fitted inside the training fold | `ScoreFrame, LabelFrame → Calibrator` |
| `policy.py` | §3.7 decision rules | `ScoreFrame, RiskFrame → ActionFrame` |
| `portfolio.py` | Top-k allocation, weight caps, turnover accounting — the cross-sectional piece `backtesting/engine.py` lacks | `ActionFrame → TargetWeights` |
| `execute.py` | Thin adapter onto the existing execution assumptions | `TargetWeights, PanelFrame → Fills, EquityCurve` |
| `metrics.py` | IC, ICIR, decile spreads, Sharpe/Sortino/Calmar, turnover, breakeven cost, DSR, block bootstrap | `… → MetricsPayload` |
| `attribution.py` | Regress strategy returns on a low-vol decile portfolio; report residual alpha | `EquityCurve → AttributionPayload` |
| `registry.py` | Experiment ledger: code hash + parameter hash + dataset hash + **trial counter** | append-only JSONL |

### Input/output contracts

```
PanelFrame      : (date, ticker, open, high, low, close, volume)  — adjusted, deduplicated
UniverseFrame   : (date, ticker, eligible: bool, adv20, reason: str | None)
FeatureFrame    : (date, ticker, f_1 … f_p)  — all ranks in [0,1]; no NaN inside the universe
LabelFrame      : (date, ticker, y_rank20, y_rank5, y_vol20, censored: bool, valid: bool)
ScoreFrame      : (date, ticker, score: float, model_id: str, fold_id: str)
OOFScoreFrame   : ScoreFrame + (produced_by_fold: str)  — invariant: produced_by_fold ≠ fold_id
ActionFrame     : (date, ticker, action: BUY|HOLD|SELL|ABSTAIN, target_weight, reason)
MetricsPayload  : nested dict; every entry carries n_obs, n_dates, n_independent_periods
DatasetManifest : (path, sha256, rows, tickers, first_date, last_date, dup_keys, nulls)
```

### Configuration

One YAML per experiment, hashed into the artefact. Nothing tunable lives in code.

```yaml
experiment_id: E2b_lgbm_rank_h5
dataset:
  path: "Thesis Dataset - Private Faculty Review/02_Adjusted_Data/Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv"
  expected_sha256: "<filled at first run and asserted thereafter>"
  expected_rows: 1080313
universe:
  adv20_min_bdt: 5000000
  min_close_bdt: 10
  min_history_sessions: 250
  require_next_bar: true
  exclude_band_locked_entry: true
label:
  horizon_sessions: 5          # 20 for the economic evaluation
  type: cross_sectional_rank
  forbid_span_closure: true
splits:
  scheme: purged_expanding_walk_forward
  purge_sessions: 20
  embargo_sessions: 20
  holdout_start: "2024-02-01"  # IMMUTABLE
  min_train_sessions: 750
model:
  kind: lgbm_lambdarank
  num_leaves: 31
  min_data_in_leaf: 200
  learning_rate: 0.05
  n_estimators: 400
  feature_fraction: 0.8
costs:
  fee_percent: 0.40            # existing BASELINE_FEE_PERCENT
  slippage_percent: 0.25       # existing BASELINE_SLIPPAGE_PERCENT
  max_volume_participation: 0.05
  starting_capital_bdt: 1000000
reporting:
  strata: [era, year, liquidity_tercile]
  era_boundaries: ["2020-03-25", "2020-05-31", "2022-07-28", "2024-01-31"]
  trial_budget_total: 24
seed: 20261128
```

### Experiment tracking, reproducibility, versioning

- Every run appends one record: `experiment_id`, code hash (git SHA + dirty flag), config hash,
  dataset SHA-256, seed, wall time, library versions, **cumulative trial count**, and the full
  metrics payload. This mirrors the content-hashing already used by
  `historical_strategy_research.py` (research §2.2), so artefacts stay comparable with the
  existing four strategies.
- **The trial counter is the input to the Deflated Sharpe Ratio.** It increments on every fit,
  including abandoned and failed ones. A run that does not increment it is a protocol
  violation, and DSR computed on an understated count is worse than no DSR at all.
- Model artefacts are named `{experiment_id}/{fold_id}/{model_id}.txt` plus a JSON sidecar.
  Scores are stored, so every metric is recomputable without refitting.
- Determinism: fixed seed; single-threaded LightGBM for bit-reproducibility
  (`num_threads: 1`, `deterministic: true`); pinned versions added to a new
  `backend/requirements/research.in` — **not** to `runtime.in`, so the production runtime stays
  ML-free.

---

## 5. Tests and acceptance criteria

The leakage tests matter more than the model tests. A model that is wrong is visible; a model
that leaks looks excellent.

| Test | Asserts | Why it is the test that matters |
|---|---|---|
| `test_no_duplicate_keys` | `dup_keys == 0`, `nulls == 0`, `rows == 1_080_313` on load | Guards against silently swapping in the 1999–2025 file, which has 68,739 duplicate keys |
| `test_feature_lookahead_zero` | Perturbing any bar at `t' > t` leaves every feature at `t` bit-identical | **The single most important test in the suite.** Mechanical proof of point-in-time correctness |
| `test_label_window_integrity` | No label spans 2020-03-25 → 2020-05-31; `y` at `t` requires a bar at `t+h` | 239 of 482 tickers have >60 internal gaps |
| `test_purge_embargo_disjoint` | For every fold, `max(train label window end) + purge ≤ min(validation decision date)` | The guarantee the whole protocol rests on |
| `test_holdout_untouched` | `holdout_start` is a module constant; any fold overlapping it raises; a config override is rejected | The test that stops the thesis-destroying mistake |
| `test_oof_disjointness` | `OOFScoreFrame.produced_by_fold ≠ fold_id` for every row | Distillation's own leakage path |
| `test_privileged_firewall` | `T*` never appears in any validation/test feature matrix; its look-ahead window ends before the purge boundary | Phase 3's specific risk |
| `test_shuffle_null` | Permuting labels within date drives IC to 0 ± 2 SE | Catches leakage no structural test can see |
| `test_privileged_shuffle_null` | Permuting `T*` targets within fold removes the Phase 3 edge entirely | If an edge survives, Phase 3 is leaking |
| `test_calibration_inside_fold` | Calibrator fitted on training-fold observations only | Normalisation/imputation leakage (protocol §2, L5–L6) |
| `test_cost_parity` | Zero-cost run reproduces the gross equity curve; costs enter once per side | Prevents double-counted or dropped costs |
| `test_trial_counter_monotonic` | Every `fit` increments the ledger | Protects the DSR input |
| `test_rank_invariance` | Monotone transform of any raw feature leaves ranked features unchanged | Confirms the scaler-free design |
| `test_determinism` | Two runs, same config, same seed → identical score hashes | Reproducibility claim |

**Acceptance criteria for the specification as a whole**

1. All of the above pass.
2. `E1a` (zero-signal) returns IC indistinguishable from zero — if it does not, the harness is
   broken and nothing downstream is interpretable.
3. `E1b` (low-volatility rank rule) reproduces mean IC ≈ **+0.099** at h = 20 on the
   development era, within Monte-Carlo error of research §5's measurement. **This is the
   calibration check on the entire pipeline**: an independent re-derivation of a number
   measured outside it.
4. `E1c` (reversed cross-sectional momentum) reproduces mean IC ≈ **+0.058** at h = 20, i.e.
   the sign flip of the measured −0.058.
5. Every metrics payload reports `n_independent_periods` alongside `n_obs`, so no reader can
   mistake 406,481 observations for 406,481 degrees of freedom.
6. The holdout period appears in no artefact produced before Gate 1 passes.

---

## 6. Compute budget

| Phase | Models | Hardware | Wall time | Storage |
|---|---|---|---|---|
| Layer 0–3 pipeline build | — | Local Windows CPU | one-off | ~400 MB intermediate Parquet |
| Phase 1 (E1a–E2b, both horizons, ~12 folds) | 5 | CPU, 1 thread | **< 1 hour** | < 100 MB |
| Phase 2 (3 teachers + E4/E5/E7, 3 `λ_kd` values) | 3 + 3 | CPU | **~2 hours** | < 300 MB |
| Phase 3 (privileged teacher + student + control) | 3 | CPU | **~1 hour** | < 100 MB |
| CPCV robustness check (one configuration only) | 1 | CPU | ~2 hours | < 200 MB |
| **Total** | | **No GPU. No Colab. No cloud.** | **< 8 CPU-hours** | **< 1 GB** |

**Where compute would be wasted, and how much.** A Transformer teacher: days of GPU time for a
component the brief itself says not to assume is superior, that Sikder's LSTM already failed to
make work on DSE, and whose own best-venue precedent (TIPS, KDD 2026) reports that scale does
not help. An HMM regime model: hours, for a component documented to mislabel the single most
important period in the sample. A drift detector: hours, to find breaks whose dates are
published. Three gradient boosters instead of one: triples Phase 2 for no new information axis
(research §5/RQ1). Together these are ~95% of the compute the brief's Stage 1–6 plan implies,
for approximately none of its information.

Dependencies to add — to a **new** `backend/requirements/research.in`, leaving `runtime.in`
ML-free:

```
lightgbm==4.*
scikit-learn==1.*
scipy==1.*
pyarrow==*
```

`scipy` is currently absent from `backend/.venv`, which is why research §5's Spearman
correlations were computed from explicit rank transforms rather than `pandas.corr(method=
"spearman")`.
