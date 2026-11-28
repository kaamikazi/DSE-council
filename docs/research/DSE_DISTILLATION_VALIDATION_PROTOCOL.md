# Leakage-safe evaluation protocol

**Status: protocol only. Not implemented.** Covers brief deliverable 6. Read
`DSE_DISTILLATION_RESEARCH.md` §3 and §6 first: the split design below is driven by the
2020 market closure, the 2022–24 price floor, and the fact that the panel contains only
**127 independent 20-session periods**.

---

## 1. What this protocol has to survive

Four facts about this dataset make the standard recipe insufficient.

| Fact | Consequence for validation |
|---|---|
| 20-session labels overlap for 19 of 20 sessions | Purging and embargo are mandatory, not optional (López de Prado 2018 / L23) |
| A **67-day total market closure**, 2020-03-25 → 2020-05-31 | No label may span it; it is a hard fold boundary, not a gap to interpolate |
| An **18-month administrative price floor**, ≈Aug 2022 → Jan 2024, during which 50–66% of stock-days had zero return and DSEX volatility fell to 3.2% | It cannot be held out (it will never recur, so holding it out tests nothing) and it cannot be pooled (it would dominate any fitted parameter). It must be **in-sample and reported separately** |
| **127 independent 20-session periods** against a proposed 12-cell matrix | Multiple-testing control is a first-class part of the protocol, not an appendix |

---

## 2. Leakage audit

Each row is a leakage channel from the brief's §15, with the specific form it takes on *this*
dataset and the specific control. **L7–L10 and L15 are the channels this project is most
likely to get wrong**, because they are the ones the existing repository has never had to
handle.

| # | Channel | Specific risk here | Control | Test |
|---|---|---|---|---|
| L1 | **Future-data leakage** in features | A rolling window silently reading past `t` across one of the 239 tickers with internal gaps | Every feature a pure function of bars ≤ `t`; gaps forward-filled only within the ticker and flagged | `test_feature_lookahead_zero` |
| L2 | **Target leakage** | Forward return appearing in a feature via a ratio or a reversal term | Feature and label code in separate modules with no shared helper | Code review + shuffle test |
| L3 | **Overlapping forward labels** | 19/20 sessions shared between consecutive 20-session labels | Purge ≥ `h`; see §3 | `test_purge_embargo_disjoint` |
| L4 | **Feature leakage via the universe** | Universe membership computed with hindsight (e.g. "names that survived") | Universe gate evaluated at `t` from data ≤ `t` only; `UniverseFrame` stores the reason | `test_universe_pit` |
| L5 | **Normalisation leakage** | A global z-score fitted across the whole sample — and 2023's volatility collapse makes this catastrophic, not marginal | **Cross-sectional rank transform within each date.** No global scaler exists to leak | `test_rank_invariance` |
| L6 | **Imputation leakage** | Filling a suspension gap with a later price | Forward-fill only; a label requiring a missing bar is invalid, not imputed | `test_label_window_integrity` |
| L7 | **Teacher prediction leakage** | A teacher scoring an observation it was trained on → the student learns a memorised score | **Out-of-fold teacher predictions only** (§4); `OOFScoreFrame` carries `produced_by_fold` and the store refuses same-fold reads | `test_oof_disjointness` |
| L8 | **Teacher validation leakage** | Teacher hyperparameters chosen using the student's validation fold | Teachers fitted with pre-declared hyperparameters; no teacher tuning on any fold the student is scored on | Config review; trial ledger |
| L9 | **Distillation leakage** | Soft target `q` computed from a teacher that saw the future | `q` built only from OOF scores; a time-ordered nested scheme (§4) | `test_oof_disjointness` + shuffle |
| L10 | **Privileged-teacher leakage** (Phase 3) | `T*` sees the future **by design** — the method's whole point and its whole danger | The four-rule firewall, §5 | `test_privileged_firewall`, `test_privileged_shuffle_null` |
| L11 | **Regime-detector leakage** | A detector fitted on the full sample labelling periods it has seen | Not applicable: `A_t` is a **known-date** indicator from a checked-in table of published regulatory dates, never estimated. This is why research §5/RQ3 drops the HMM |
| L12 | **Teacher-reliability leakage** | "This teacher was good in 2021, so weight it up in 2021" | Weights use information only through `t − h − e`; pre-declared shrinkage `γ = 0.5` (architecture §3.5). **Not built in Phase 1–3** | Code review |
| L13 | **Threshold-optimisation leakage** | Tuning the edge threshold or `k` on the holdout | `2κ` and `k = 15` are pre-declared constants; any change is a new logged trial | Trial ledger |
| L14 | **Portfolio-construction leakage** | Weighting by realised forward volatility | Weights use `σ̂` from a model, or trailing volatility through `t` | `test_feature_lookahead_zero` |
| L15 | **Repeated test-set evaluation** | The classic thesis failure: the holdout becomes a validation set one glance at a time | Holdout boundary is a **module constant**; folds overlapping it raise; **the holdout is evaluated once per phase, after the gate** | `test_holdout_untouched` + ledger |
| L16 | **Cross-sectional date leakage** | A train/test split that puts some names from date `t` in train and others in test | **Splits are by date, never by observation.** All of `U_t` falls on one side | `test_split_by_date` |
| L17 | **Survivorship bias** | Delisted names absent from the 2012–26 panel (only 6 tickers exit before 2025 — research §3.4) | Cannot be removed: no point-in-time membership source exists (`README.md` open problem #3). **Bound it** using the 1999–2025 file's delisting evidence and report the bound | Documented limitation |
| L18 | **Censoring treated as noise** | ~25% of labels mechanically set by circuit bands, zero-return days and the floor | Censoring flags; censored observations excluded from scoring in Phases 1–2; modelled in Phase 3 | `test_censor_flags` |

---

## 3. Splits

### 3.1 Era structure

```
2012-10-01 ─────────────────────────────────────────────────────── 2026-01-22
│                                                                            │
├── DEVELOPMENT ──────────────────────────────────┤ embargo ├── HOLDOUT ──────┤
   2012-10-01 … 2023-12-31                         20 sess   2024-02-01 …
                                                              2026-01-22
   eras inside development:
     E_pre     2012-10-01 … 2020-03-24   normal
     E_closure 2020-03-25 … 2020-05-31   MARKET CLOSED — no labels span this
     E_recover 2020-06-01 … 2022-07-27   normal
     E_floor   2022-07-28 … 2023-12-31   PRICE FLOOR — in-sample, reported apart
```

**The holdout starts 2024-02-01 and is immutable.** Two reasons it is placed there rather than
anywhere else:

1. It is the first post-floor normal market. Monthly zero-return share falls to 31.7% in
   Jan 2024 and **11.2% in Feb 2024** (research §3.3), so Feb 2024 is where normal price
   formation resumes.
2. It gives **~490 sessions ≈ 24 independent 20-session periods** and 470 eligible tickers —
   thin, but a real out-of-sample period in a market whose price mechanism is working.

**The floor era stays in-sample.** Holding it out would test generalisation to a
once-ever administrative intervention, which is not a question anyone needs answered. Pooling
it would let 18 months of mechanically-zero labels dominate every fitted parameter. So: train
on it, and **report every metric stratified by era**, with `E_floor` always broken out.

**Honesty note on the diagnostics already run.** The measurements in `DSE_DISTILLATION_RESEARCH.md`
§5 and §6 were computed on 2012-10-01 → 2023-12-31 only. No data on or after 2024-01-01 was
read, ranked, correlated or inspected. The holdout is genuinely untouched as of 2026-11-28.
That claim is falsifiable from the scratchpad scripts, which hard-code
`A = A[A.Date <= "2023-12-31"]`.

### 3.2 Purged expanding walk-forward — the primary scheme

```
fold 1:  train 2012-10-01 … 2016-12-31 │purge│embargo│ validate 2017-03-01 … 2017-12-31
fold 2:  train 2012-10-01 … 2017-12-31 │purge│embargo│ validate 2018-03-01 … 2018-12-31
…
fold 7:  train 2012-10-01 … 2022-12-31 │purge│embargo│ validate 2023-03-01 … 2023-12-31
```

- **Expanding**, not rolling. With 127 independent periods, discarding early data to chase
  recency costs more power than non-stationarity costs accuracy. Rolling-window is **A4** in
  the ablation plan, tested once, not assumed.
- **Purge = `h` sessions (20).** Training labels whose forward window overlaps the validation
  period are removed. The repository's existing `PURGE_SESSIONS = 75` is derived from the
  longest *moving-average lookback* in its parameter grid — a different quantity. Here the
  binding overlap is the *label horizon*, so purge = `h`. If a feature with a longer lookback
  is ever added, purge becomes `max(h, longest_lookback)`.
- **Embargo = 20 sessions** after the purge, before validation begins. Justification: DSE
  settles T+2 and the panel shows 2.43% locked days and 0.78% of days at the ±10% tier, so
  information bleeds across a few sessions through partially-filled queues and band-limited
  adjustment. Twenty sessions is one label horizon — conservative, round, and pre-declared
  rather than tuned.
- **Minimum 750 training sessions** before any fold is scored.
- Folds respect era boundaries: no fold's purge or embargo window may sit inside `E_closure`.

### 3.3 What each scheme can and cannot estimate

This is the brief's explicit question, and the answer determines why walk-forward stays
primary despite Arian et al. (2024).

| Scheme | Estimates | Cannot estimate | Role here |
|---|---|---|---|
| **Purged expanding walk-forward** | Performance of a strategy deployed forward in time, with the regime sequence the market actually had, and with the training set that would actually have been available | The distribution of outcomes over counterfactual histories. Being a single path, it has high variance and is a weak guard against false discovery (Arian et al. 2024) | **PRIMARY.** It is the only scheme whose estimand matches the thesis claim ("could this have been run on DSE") |
| **CPCV** | The distribution of out-of-sample performance over many train/test recombinations → PBO and a better-powered DSR | Anything path-dependent: turnover, drawdown sequence, compounding, regime-ordering effects. On this panel it will also **recombine the floor era into training sets that never existed**, which is a real distortion, not a technicality | **ROBUSTNESS CHECK on one configuration only** (§6) |
| **Purged K-fold** | Same as CPCV with a single partition | As CPCV, with less power | Not used |
| **Plain K-fold** | Nothing defensible here | — | Forbidden. Bergmeir et al. (2018) permit it for purely autoregressive models with uncorrelated errors; 20-session overlapping cross-sectional labels are neither |

**Why not make CPCV primary, given that Arian et al. (2024) report it dominating
walk-forward on PBO and DSR?** Three reasons, stated so the thesis can defend the choice
rather than dodge it. (1) Their evidence is from a synthetic controlled environment plus
S&P 500 data — a continuously traded, deep, uncensored market with no administrative price
floor. (2) CPCV's estimand is not the thesis's claim: a recombination that trains on 2023 and
tests on 2017 answers a question about the function class, not about deployability. (3) On this
panel, recombination mixes an 18-month price-controlled regime into training sets that could
not have existed, so the resulting distribution is over histories that are not merely
counterfactual but structurally impossible. **The correct resolution is to run both and report
both**, with walk-forward as the headline and CPCV's PBO as the overfitting diagnostic. That is
what `KNOWN_LIMITATIONS.md` already identifies as owed, and it is discharged in §6.

---

## 4. Out-of-fold teacher predictions

The step where distillation pipelines leak. The student's soft target `q` must never contain a
teacher's in-sample score.

**Nested, time-ordered scheme.** Inside each outer fold's training block:

```
outer fold k: train block TR_k , validation block VA_k

  split TR_k chronologically into J = 4 inner blocks  B_1 … B_4
  for j = 2 … 4:
      fit teacher T^m on B_1 … B_{j-1}            (purge h sessions at the seam)
      score B_j                                    → OOF scores for B_j
  B_1 has no OOF score and is EXCLUDED from student training
  student fitted on OOF scores over B_2 … B_4 only
  teacher refitted on all of TR_k, then applied to VA_k for E4 ensemble evaluation
```

Invariants, each test-enforced:

1. No observation's OOF score comes from a model that saw it. (`test_oof_disjointness`)
2. Inner blocks are chronological. A random inner split would let a teacher trained on 2022
   score 2015 — a backwards-in-time prediction with no deployment meaning.
3. Each inner seam is purged by `h`.
4. `B_1` is discarded from student training. Losing ~25% of the student's training rows is the
   price of a clean soft target; paying it in data is correct, paying it in leakage is not.
5. The teacher used for **E4** (static ensemble, scored on `VA_k`) is refitted on all of
   `TR_k`. E4 and E7 therefore both see the same information budget, which is what makes
   Gate 2 a fair comparison.

---

## 5. Phase 3 privileged-teacher firewall

Phase 3 (architecture §3.6) deliberately gives the teacher future information. Four rules, all
test-enforced; a breach invalidates the phase, not just the run.

1. **Target only, never a feature.** `T*`'s output may appear only on the right-hand side of
   the student's loss. Appearance in any `FeatureFrame` is a hard failure.
   (`test_privileged_firewall`)
2. **Refit inside every training fold.** `T*` is fitted on `TR_k` only, and its privileged
   look-ahead window `z` must terminate **before** the fold's purge boundary — not before
   `VA_k`, before the *purge*. A teacher whose look-ahead reaches into the purge gap has
   crossed the boundary the purge exists to create.
3. **Never applied outside training.** No censored observation in `VA_k` or the holdout
   receives an imputed target. Validation and test scoring use realised labels on uncensored
   observations only.
4. **Trained on uncensored, applied to censored.** `T*` learns the mapping
   `(x, z) → y` from observations where `y` is real, then imputes where it is not. It never
   trains on a censored label, which is what makes it an imputation model rather than an
   oracle.

**Two mandatory controls.**

- **Hard negative, `E6-ctrl`:** a student trained with censored observations simply dropped. If
  `E8` does not beat `E6-ctrl`, label repair accomplished nothing and the phase reports a null.
- **Privileged shuffle test:** permute `T*`'s imputed targets within fold. Any edge surviving
  the permutation is leakage, not information. (`test_privileged_shuffle_null`)

---

## 6. Multiple-testing control

With 127 independent 20-session periods, this is where the thesis is won or lost.

### 6.1 Trial ledger

Every fit increments a cumulative counter: Phase 1 and 2 configurations, abandoned runs,
failed runs, hyperparameter variants, the three `λ_kd` values, both horizons, every ablation.
**Pre-declared budget: 24 trials for Phase 1, 24 for Phase 2, 12 for Phase 3.** Exceeding a
budget is permitted but must be reported, and the excess enters the DSR.

Understating `N` is the most common way a Deflated Sharpe Ratio is rendered meaningless, and it
is nearly always accidental.

### 6.2 Required effect sizes — pre-declared

From research §6, with SD(IC) ≈ 0.19 and 127 independent periods:

| Bar | Required mean |IC| | Use |
|---|---|---|
| *t* = 2.0 | **0.034** | Gate thresholds |
| *t* = 3.0 (Harvey, Liu & Zhu 2016) | **0.051** | Headline claims |

At h = 5 there are 533 independent periods, so the *t* = 2 bar falls to ≈ 0.016 — which is why
model selection runs at h = 5 and economic evaluation at h = 20. **Select on one, report on
both, never select on the horizon you headline.**

### 6.3 Statistical reporting, mandatory for every experiment

- **Mean IC, ICIR, and *t* computed with `n_eff = n_dates / h`.** Reporting *t* on 406,481
  observations instead of 127 periods inflates it by a factor of ~57.
- **Deflated Sharpe Ratio** (Bailey & López de Prado 2014 / L24) with the honest trial count
  and the observed skew and kurtosis of the strategy's returns.
- **Probability of Backtest Overfitting** (Bailey, Borwein, López de Prado & Zhu 2017 / L25 —
  the published *Journal of Computational Finance* 20(4) version, which should replace proposal
  reference [7]) from the CPCV run in §6.4.
- **Stationary block bootstrap** confidence intervals, block length ≈ `2h` = 40 sessions, for
  every Sharpe and IC figure. I.i.d. bootstrap is invalid on overlapping labels.
- **Era-stratified results**, always, with `E_floor` broken out. A pooled number that averages
  an 18-month price-controlled market with a functioning one is not interpretable.
- **Low-volatility attribution.** Regress strategy returns on a low-volatility decile
  portfolio and report residual alpha. Research §5/RQ1 makes this the standing null
  hypothesis: low volatility is the only signal clearing *t* = 3, so any headline result must
  show what survives it.
- **Breakeven cost and breakeven risk-free rate**, matching the column `README.md` already
  reports for the four existing strategies.

### 6.4 CPCV robustness check

Run **once**, on the single best Phase-1 configuration, after Gate 1:

- 8 groups, test sets of 2 groups → 28 paths; purge `h`, embargo 20.
- Report the distribution of out-of-sample IC and Sharpe across paths, plus PBO.
- Groups are contiguous date blocks respecting era boundaries.
- **Interpretation is explicitly limited**: CPCV here estimates the overfitting probability of
  the *configuration*, not the deployability of the *strategy*. Paths that train on `E_floor`
  and test earlier are reported, but flagged as structurally impossible histories (§3.3).
- This discharges the open item in `KNOWN_LIMITATIONS.md` ("Combinatorial Purged CV is not
  implemented … a CPCV robustness check is still owed").

---

## 7. Holdout discipline

1. The holdout boundary `2024-02-01` is a module constant. Any fold overlapping it raises.
2. **The holdout is evaluated at most once per phase, and only after that phase's gate has
   passed on walk-forward validation.** Three evaluations total across the whole programme.
3. Each holdout evaluation is logged with a timestamp, the full configuration hash and the
   cumulative trial count **before** the evaluation.
4. A failed holdout evaluation is reported, not retried. Retrying after a failure converts the
   holdout into a validation set, which is L15.
5. No plot, table, correlation or summary statistic of post-2024-01-31 data appears in any
   artefact produced before Gate 1 passes.

---

## 8. Pre-registration checklist

Fix all of this, in writing, before the first fit. Modelled on Arnott, Harvey & Markowitz
(2019 / L28) and Kapoor & Narayanan's model info sheets (2023 / L30), and serving the role the
unverified SSRN FEIC checklist (paper list D19) would otherwise serve.

- [ ] Hypothesis stated, with the direction of the expected effect
- [ ] Standing null declared: *any measured edge is the emerging-market low-volatility effect*
- [ ] Dataset path and expected SHA-256 recorded
- [ ] Universe rules fixed (ADV ≥ 5M BDT, close ≥ 10 BDT, ≥ 250 sessions, next bar exists, not band-locked)
- [ ] Target fixed (cross-sectional rank, h = 5 selection / h = 20 evaluation)
- [ ] Feature list frozen at ~15 in three families
- [ ] Split scheme, purge (20), embargo (20) and holdout boundary (2024-02-01) fixed
- [ ] Cost assumptions fixed (0.40% fee, 0.25% slippage, 5% participation) and the scenario grid declared
- [ ] Decision-policy constants fixed (`2κ` threshold, `k = 15`, 10% position cap)
- [ ] Trial budgets declared per phase (24 / 24 / 12)
- [ ] Gate thresholds declared (ΔIC ≥ 0.034)
- [ ] Primary and secondary metrics declared
- [ ] Era strata and boundaries declared
- [ ] Stop rules declared: **what result causes the programme to end and be written up as a null**
- [ ] Negative-result commitment recorded: failed experiments are reported, not deleted
- [ ] Governance decision recorded: whether the 482-name panel is inside or outside the repository's provenance regime (research §3.1)
