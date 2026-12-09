# Phase 1d — robustness, and three corrections to the Phase 1 record

Run 2026-12-05. Discharges items 3 and 5 of `DSE_DISTILLATION_PHASE1_RESULTS.md` §9 and
the standing CPCV item in `KNOWN_LIMITATIONS.md`. **Neither check changes the Gate 1
conclusion**, which is what §9 predicted. Two of the three corrections below matter more
than the checks do.

Code: `backend/app/research/distillation/cpcv.py`, entry point
`runner.run_cpcv_robustness()`. Artefact: `reports/research_distillation/phase1d_robustness_report.json`.

---

## 1. Correction: the feature count was wrong in both directions

The write-up says "16 declared, 13 effective". Measured on the panel, the code declared
**17** and 3 were dead, so effective was **14**.

| | trend | risk | reversal | context | total |
|---|---:|---:|---:|---:|---:|
| Declared before this run | 4 | 4 | 4 | 5 | **17** |
| Dead (date-constant) | 0 | 0 | 0 | 3 | **3** |
| Declared after removal | 4 | 4 | 4 | 2 | **14** |

`c_zero_share_20` and `c_lock_share_20` are alive — each varies on 99.40% of dates. The
three market-state columns `mkt_vol_20`, `mkt_mom_60` and `mkt_dd` varied on **0.00%**.

Affected statements: §7's coefficient table, §9 item 5, `README.md`, and the
one-sentence finding's "13 ranked features". The correct figure is 14.

## 2. The removal was a bookkeeping correction, not a trial

A market-level series takes one value per date, so every name ties on it, and
`rank_within_date`'s `(avg_rank − 1)/(count − 1)` maps a full tie to exactly 0.5. All
three ranked columns were constant 0.5 across 420,646 eligible rows.

Ridge fits an intercept and penalises coefficients but not that intercept, so a constant
column's contribution is absorbable at zero penalty cost: the penalised optimum sets its
coefficient to exactly zero. That is why §7 observed `0.0000` for all three, and why
dropping them cannot change a prediction. No refit was required to establish it, and no
selection trial was incurred.

Pinned by `test_constant_rank_column_cannot_affect_a_ridge_prediction` (the estimator
property, on a synthetic design) and `test_a_date_constant_column_ranks_to_exactly_one_half`
(the ranking mechanism, on the real helper).

## 3. Correction: §9 item 5's re-derivation is not needed

Item 5 asks for "a re-derivation of the required effect sizes at 13 effective features
rather than 16". The §6.2 bars do not depend on the feature count. They are
`t · SD(IC) / √n_periods`, and they reproduce exactly:

| | computed | published |
|---|---:|---:|
| h = 20, n = 127, t = 2 | 0.0337 | 0.034 |
| h = 20, n = 127, t = 3 | 0.0506 | 0.051 |
| h = 5, n = 533, t = 2 | 0.0165 | 0.016 |

Dimensionality was never a binding constraint either: 420,796 eligible rows against 14
features is 30,057 observations per parameter. What the count does affect is any claim
phrased as "13 features"; that wording is wrong, the arithmetic behind the bars is not.

---

## 4. CPCV robustness distribution

One configuration (`E2a_ridge`), h = 20, 8 contiguous blocks, 2-block test sets → 28
paths, purge 20, embargo 20, development only.

| | paths | mean IC | median | SD | min | max | positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| All paths | 28 | **0.1241** | 0.1263 | 0.0254 | 0.0740 | 0.1830 | 28/28 |
| Structurally possible | **1** | 0.1352 | — | — | — | — | 1/1 |

The distribution is tight, entirely positive, and centred close to the walk-forward
+0.1167. **It does not contradict the Phase 1 forecast.** It also cannot support it in
the way a first reading suggests, for the reason in the next section.

## 5. Why CPCV cannot speak to deployability on this panel — quantified

**27 of 28 paths are structurally impossible**: they train on data later than data they
test. With contiguous blocks and 2-block test sets this is forced, not incidental — the
only combination whose training all precedes its testing is the one testing the final two
blocks.

And that single surviving path, `cpcv_6_7`, tests **2021-03-25 → 2023-12-28**, a window
that contains the whole administrative price-floor era. So the one structurally possible
path is also the one most contaminated by the regime the programme already flags as
inflating results — the same reason `README.md` says to quote +0.0906 rather than
+0.1167.

The stratification therefore degenerates: there is no usable sample of possible histories
to compare against. This is not a defect in the harness; it is the protocol's own
objection to CPCV (§3.3, "recombination mixes the floor era into training sets that could
not have existed"), now measured. It vindicates keeping walk-forward as the headline and
CPCV as a diagnostic only.

## 6. Probability of backtest overfitting

PBO needs a different geometry from the distribution above, and conflating them produces
a number with no estimand. It ranks candidate **configurations** within each split, so it
is undefined on one configuration, and the combinatorially symmetric construction uses
**equal halves** — `C(8, 4) = 70` splits, not 28. `run_cpcv` therefore returns
`pbo: None` with that reason, and `run_pbo` does the CSCV run separately.

Configurations: `E1b_low_volatility`, `E1c_momentum_long`, `E1c_momentum_reversed`,
`E2a_ridge`. `E1a_zero_signal` is excluded because it has no parameters and would pad the
ranking denominator with a cell no researcher would select; `E2b_lgbm_rank` on cost, and
because Phase 1 already established it loses to ridge by 0.038 IC.

| | value |
|---|---:|
| PBO | **0.0000** |
| Splits used | 70 / 70 |
| Median logit | 1.9459 |
| Mean out-of-sample rank of the in-sample pick | 0.9857 |

**Read this narrowly.** PBO = 0 says that choosing ridge over those three rules was
reliable in every split — the *selection* was not a fluke. It says nothing about whether
the ridge forecast is economically real, and it must not be quoted as evidence of that.
Phase 1c already established the edge is substantially a liquidity premium that costs
destroy. With one configuration dominating a small candidate set, a PBO near zero is also
close to mechanical, which
`test_pbo_is_low_when_one_configuration_is_genuinely_better` demonstrates directly.

---

## 7. Trial accounting, and why the published DSR did not move

The published Deflated Sharpe of **0.0063** was computed with `n_trials: 36` — the ledger
count when Phase 1b ran. Phase 1c then appended 6 attribution regressions, so a plain
`trial_count()` had already drifted to 42, and `README.md`'s instruction to "carry the
cumulative count" would have silently deflated any rerun onto a basis the published figure
never used.

`registry.selection_trial_count()` now counts configurations tried rather than fits
performed, and returns exactly **36**:

| outcome | entries | counts toward DSR | why |
|---|---:|:---:|---|
| `walk_forward_complete` | 24 | yes | fits a candidate and compares it |
| `policy_sweep_cell` | 12 | yes | six cells, best selected |
| `attribution_analysis` | 6 | no | explains a fixed model, fits no forecaster |
| `robustness_cpcv` | 1 | no | 28 refits of one declared configuration |
| `robustness_pbo` | 1 | no | 70 refits of declared configurations |
| **ledger total** | **44** | | **selection basis: 36** |

Counting a robustness refit or an attribution regression would mean a researcher who
checked their work harder reported a worse DSR than one who did not, which inverts the
statistic. Every fit is still recorded — an unrecorded fit is a protocol violation — and
the classification lives in code because the ledger is append-only. Pinned by
`test_only_genuine_selections_deflate_the_sharpe_ratio`.

The published 0.0063 is therefore unchanged, and now justified rather than coincidental.

---

## 8. The paired ridge-versus-rule test (§9 item 2)

Run 2026-12-06. `runner.run_paired_ridge_vs_rule()`, scored through the same fold loop and
the same `fwd_{h}` target as `run_model`, so the marginals below reproduce the published
numbers: ridge 0.11656 against the headline +0.1167 full-sample, and 0.09044 against the
+0.0906 pre-floor.

### Why the paired test was the right one

| | ridge IC | low-vol IC | marginal 95% intervals |
|---|---:|---:|---|
| Full development | 0.11656 | 0.09682 | [0.087, 0.148] vs [0.059, 0.134] — **overlap** |
| Pre-floor | 0.09044 | 0.07411 | [0.058, 0.121] vs [0.028, 0.118] — **overlap** |

The two IC series correlate at **0.855** (full) and **0.862** (pre-floor), because both are
driven by the same market on the same dates. Differencing within date removes that shared
component: SD falls from ≈0.19 to **0.098**, which is why a paired comparison can be
decisive where the marginals cannot. §3's overlapping marginal intervals were simply the
wrong instrument, exactly as §9 item 2 suspected.

### Result, and the statistic that matters

| | paired difference | *t* | n dates | block bootstrap 95% | p(≤0) |
|---|---:|---:|---:|---|---:|
| Full development | **+0.01974** | 7.28 | 1335 | [0.00301, 0.03651] | **0.012** |
| **Pre-floor** | **+0.01633** | 5.07 | 927 | **[−0.00538, 0.03633]** | **0.0725** |

**On the full sample, ridge beats the low-volatility rule and the bootstrap excludes
zero.** On the clean pre-floor era it does not: the interval spans zero and p = 0.0725.

The two statistics disagree, and the block bootstrap is the one to quote. The paired *t*
assumes independent observations, which overlapping 20-session labels violate — the
protocol says so explicitly at §6.3, and it is why block length 2h exists. A *t* of 5.07
beside a bootstrap interval containing zero is the signature of exactly that violation.

**So in the clean era, ridge's advantage over the low-volatility rule is not established at
conventional significance.** The standing null — "ridge is a low-volatility portfolio" — is
weakened but not rejected there. That sits consistently with Phase 1c: orthogonalising
against risk and liquidity in the same era leaves +0.0139 at *t* = 0.76.

### Era breakdown

| era | paired difference | *t* | n |
|---|---:|---:|---:|
| `E_floor` | **+0.03661** | 6.01 | 290 |
| `E_recover` | +0.02023 | 3.70 | 418 |
| `E_pre` | +0.01239 | 3.50 | 607 |
| `E_closure`, `E_unwind` | insufficient | — | 1, 19 |

Ridge's advantage over the rule is **largest during the administrative price floor** and
smallest in the clean pre-floor era. That is the same pattern as the raw IC (+0.1167 full
versus +0.0906 clean) and the same reason `README.md` says to quote the pre-floor figure:
the full-sample advantage is substantially a floor-era effect.

### Accounting

Both configurations were already declared and neither is selected here, so the run is
recorded as `robustness_paired_test` and does not deflate the Sharpe ratio. The ledger now
holds 46 entries; the selection basis is unchanged at **36**.

---

## 9. The survivorship bound (§9 item 4) — the premise is false

Run 2026-12-06. Reproduce with `docs/research/diagnostics/14_survivorship_bound.py`.

Item 4 asks for "the survivorship bound **from the 1999–2025 file's delisting evidence**".
That file has no usable delisting evidence. Its only delisting signal is each symbol's last
observation, and two tests show that field records where the series was truncated during
assembly, not when the company stopped trading.

### Test 1 — the apparent delistings cluster absurdly

Of 534 symbols, 109 have a last observation more than a year before the file ends
(2025-04-08). Their months:

| Jan | Mar | May | Jun | Jul | Aug | Sep | Oct | Nov | **Dec** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 1 | 1 | 2 | 2 | 5 | 4 | 2 | **87** |

**80% fall in December**, against roughly 8% under a uniform distribution, and inside
December they bunch in the first eleven days — 21 on Dec 5 alone, 35 of them in 2009. Yet
the file itself runs to Dec 27–31 in every year from 2012 on. Symbols that stop in *early*
December while the file continues for three more weeks have been truncated, not delisted.

### Test 2 — four of five testable cases are demonstrably false

Five of the 109 also appear in the adjusted 2012–2026 panel, so their "death" can be
checked directly:

| symbol | 1999–2025 last seen | panel last seen | panel sessions after | verdict |
|---|---|---|---:|---|
| APEXWEAV | 2010-12-10 | 2026-01-22 | 1001 | **falsified** |
| BENGALBISC | 2009-12-08 | 2026-01-22 | 952 | **falsified** |
| HIMADRI | 2008-05-25 | 2026-01-22 | 549 | **falsified** |
| WONDERTOYS | 2009-12-05 | 2026-01-22 | 960 | **falsified** |
| BXSYNTH | 2023-10-19 | 2020-09-07 | 0 | consistent |

Four companies kept trading for 549 to 1,001 sessions after the date this file implies they
died. **Item 4 is not computable as written**, and no bound should be built on that field.

### What is measurable instead

The adjusted panel carries real lifecycle structure, which is worth recording because
earlier documentation describes the research data as one identical window per symbol — true
of the 15-symbol governed subsets, not of the 482-name panel:

- **223** names start more than 30 days after the window opens (staggered listings)
- **52** names stop more than 30 days before it closes (exits)
- exits spread across months — `{Jan 3, Feb 2, Mar 4, May 2, Jun 5, Jul 2, Aug 2, Sep 4, Oct 5, Nov 12, Dec 11}` — with none of the December artefact

Weighting those exits by whether the strategy could ever have held them, under the three
primary gates (ADV20 ≥ 5,000,000 BDT, close ≥ 10 BDT, 250 sessions of history):

| | |
|---|---:|
| Exiting names ever eligible | **8 of 52** |
| Their eligible name-sessions | 4,050 |
| All eligible name-sessions | 435,806 |
| **Survivorship exposure bound** | **0.93%** |

The liquidity gate absorbs most of the exposure: names that leave the panel are
overwhelmingly names the strategy could never have bought. And 46 of the 52 exits occur in
2025, within twelve months of the window end, which is coverage taper rather than
delisting — so genuine mid-sample exits number about six and 0.93% is an upper bound.

For scale, the result this would have to overturn is a post-attribution residual of +0.0139
at *t* = 0.76. A sub-1% change in the eligible universe cannot move that.

### What remains unbounded, and must be said in the write-up

This bounds names that **leave** the panel. It cannot bound names the vendor **never
included**, which is the stronger form of survivor selection. That needs an independent
listing register; the 1999–2025 file was the only candidate in the repository and Tests 1
and 2 rule it out. The honest statement for the thesis is that panel-exit survivorship is
bounded below 1%, and vendor-level selection is unquantified for want of a listing source —
not that survivorship bias has been excluded.

The script's gate is the three primary criteria only, not the full pipeline's `valid_h` and
censoring filters, so its eligible total (435,806) differs slightly from the pipeline's
(420,796). The ratio is computed consistently within the script either way.

---

## 10. Still owed

Items 2, 3, 4 and 5 of §9 are all discharged here — item 4 by showing its premise is false
and bounding what can be bounded instead. Remaining:

- **Item 6, ablations A5–A12**, which need an explicit budget extension and would be
  genuine selection trials.
- **An independent DSE listing register**, if vendor-level survivor selection is ever to be
  quantified rather than disclosed. Nothing in the repository supplies one.

Note that `dataset.load_panel()`'s refusal of duplicate keys was never the real obstacle to
item 4: the bound needs listing dates, not prices, and duplicates do not affect a per-symbol
min/max. The guard stays as it is, and the diagnostic reads the file directly rather than
through the loader.
