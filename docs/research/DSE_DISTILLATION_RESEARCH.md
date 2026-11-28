# Adaptive teacher–student learning for the Dhaka Stock Exchange: a research audit

**Status: research only. Nothing in this document has been implemented. No existing module,
strategy, dataset or test was modified. No model was trained.**

Compiled 2026-11-28 against commit `6227cb1` on `main`.

Companions: `DSE_DISTILLATION_ARCHITECTURE.md`, `DSE_DISTILLATION_EXPERIMENT_MATRIX.md`,
`DSE_DISTILLATION_VALIDATION_PROTOCOL.md`, `DSE_DISTILLATION_PAPER_LIST.md`.

> **Phase 1 has since been built and run. Gate 1 failed at both horizons; Phase 2 does not
> run. Ridge reaches mean IC +0.1167 (t = 5.70) and returns +11.96% gross but +1.17% net.
> See `DSE_DISTILLATION_PHASE1_RESULTS.md`, which supersedes this document wherever the two
> disagree.** The ±2.00% circuit-tier claim in §3.6 was also wrong and is corrected in place.

---

## 1. Executive verdict

**Is this research direction worth pursuing? Partly — but not as proposed, and not for the
reason proposed.**

The proposed architecture (six heterogeneous teachers → regime-weighted distillation → a
student → a decision policy) should **not** be built. Six findings, four of them measured on
your own data, close it off:

1. **The complementarity premise fails on measurement.** Across the 482-name adjusted DSE
   panel there are approximately **three orthogonal predictive axes**, not six. Trend signals
   are mutually redundant (20-day momentum vs. 50-day MA distance: IC correlation **0.88**;
   60- vs. 120-day momentum: **0.74**), and the two risk signals are the same factor with
   opposite sign (low-volatility vs. mean range: **−0.95**). A single model given all three
   feature families can reach everything the teachers can. (§5, RQ1)

2. **Teacher disagreement carries essentially no reliability information.** The correlation
   between date-level signal disagreement and date-level information coefficient on your data
   is **−0.002**. Not weak — zero. Disagreement is a mild forward-volatility proxy and nothing
   more. Independently corroborated by arXiv:2603.13252, which finds aggregated per-stock
   uncertainty is not a reliable detector of regime-wide failure. (§5, RQ4)

3. **The regime-conditioning question has already been answered on DSE, three weeks ago, and
   the answer was no.** Sikder (2026, `10.21203/rs.3.rs-11137245/v1`, posted 4 Nov 2026)
   tested HMM regime-conditioned forecasting on 42 DSE securities across 17 sectors and three
   independent panels with LightGBM and LSTM among five models, leakage-safe walk-forward,
   Diebold–Mariano tests, a Deflated Sharpe Ratio, a stationary block bootstrap, itemized DSE
   costs and a liquidity constraint. **No model beat the naive benchmark on any panel.
   LightGBM was significantly worse than naive on all three. The regime-conditioned strategy
   lost the majority of capital on all three.** And the HMM systematically misclassified the
   floor-price freezes as low-risk. (§5, RQ3; §4)

4. **You do not have the statistical power to run the proposed 12-experiment matrix.** At a
   20-session horizon the liquid panel contains **127 non-overlapping periods**. With an
   observed cross-sectional IC standard deviation of 0.19, detecting a signal at *t* = 2
   requires |IC| ≥ **0.034**, and clearing the Harvey–Liu–Zhu multiple-testing bar of *t* = 3
   requires |IC| ≥ **0.051**. Exactly one of nine candidate signals clears the second bar.
   Twelve experiments against 127 independent periods is a false-discovery engine. (§6)

5. **Distillation's actual purpose does not apply here.** Distillation exists for compression
   (Buciluǎ et al. 2006; Hinton et al. 2015). You have no deployment constraint — a
   gradient-boosted model over 400,000 rows trains in seconds on your laptop. And the main
   peer-reviewed study of whether distillation transfers knowledge at all (Stanton et al.,
   NeurIPS 2021) finds students fail to match teacher predictive distributions even with
   capacity to do so, and that matching the teacher more closely does not reliably improve
   generalization. (§7)

6. **The prerequisite does not exist.** Contrary to the brief, **there is no Random Forest and
   no machine learning of any kind in this repository.** No `scikit-learn`, `lightgbm`,
   `xgboost`, `torch` or `tensorflow` appears in `backend/requirements/runtime.in` or anywhere
   under `backend/app`. There is no feature pipeline, no label construction, no out-of-fold
   prediction machinery and no cross-sectional backtester. Experiment E0 has no baseline to
   compare against; it has to be written first. (§2)

**What is the strongest version of the idea?** Not distillation of model families — **the
market's administrative state as the scientific object.** DSE is one of very few equity
markets with an 18-month, exchange-wide, administratively imposed price floor sitting inside a
liquid daily panel of ~480 names, immediately preceded by a 67-day total market closure. Your
data shows the floor drove the share of exactly-zero stock-day returns from 10–12% to **65.6%
(Dec 2022)**, held it near 50% through all of 2023, and released it to 11.2% by Feb 2024, while
DSEX annualised volatility collapsed to **3.2% in 2023** against 21–23% in 2012 and 2020. That
is a natural experiment in **label censoring**: identical feature-generating process, identical
universe, dependent variable mechanically destroyed and then restored. Nobody has studied it.

Within that frame, distillation earns exactly one defensible role, and it is a good one:
**censored-label distillation under privileged information.** On a day when a stock is pinned
at a circuit band or a floor, the realised return is censored and the latent return is
unobserved. A teacher permitted to see post-hoc information — the subsequent uncensored path,
the cross-sectional peer response — produces a soft target that is a *better estimate of the
latent label* than the censored realised label. Distilling that into a student restricted to
point-in-time features is precisely Lopez-Paz et al.'s generalized distillation / LUPI setting
(ICLR 2016). This is the only version in which distillation does something a static ensemble
structurally cannot: **it repairs the label, not the function class.** It is novel for DSE,
cheap, and falsifiable.

**What is the biggest risk?** Not that the models fail. It is that you spend the thesis
building a six-teacher architecture, obtain the same null Sikder already published, and have
no contribution left — because the null was not yours and the architecture was never the
question. The second-biggest risk is quieter: **in 2023, 49.7% of stock-days had no intraday
range at all** (high = low) against 2.1–2.9% in a normal year, and the daily limit is a
measured step function of price level (10% / 8.75% / 7.50% / 6.25%). Your labels are
*censored*, not merely noisy, and no amount of model sophistication fixes a censored
dependent variable.

**What should you build first?** One honest cross-sectional ranking baseline on the 482-name
adjusted panel, with purged walk-forward validation, realistic costs, and a pre-registered
trial count. Five models, one target, one gate. Full specification in §11 and
`DSE_DISTILLATION_EXPERIMENT_MATRIX.md`. Estimated cost: a few CPU-hours, no GPU.

**What should you not build?** In priority order: a Transformer teacher; an HMM regime
detector; a learned gating network; adaptive teacher reweighting; online or incremental
learning; any drift detector; representation-level distillation between trees and networks;
and more than two teachers before E2 passes its gate. Nothing in your data or the literature
justifies any of them yet, and §4's HMM result is an active argument against one of them.

**Honest bottom line.** On present evidence the most likely outcome of the full programme is:
*a calibrated single gradient-boosted ranker is as good as anything built on top of it, most
of its measured edge is the emerging-market low-volatility effect (Blitz, Pang & van Vliet
2013) rather than a forecasting gain, and net of your existing 1.30% round-trip cost
assumption none of it clears a Bangladeshi risk-free rate.* That is a publishable thesis — the
one this repository's `README.md` is already honest enough to be heading towards. It is a
better thesis than a distillation architecture with no null to report.

---

## 2. What is actually in the repository

Inspected: `README.md`, all 20 live `docs/*.md`, `backend/app/**`, `backend/tests/**` (54 test
modules), `backend/requirements/*.in`, `data/research_datasets/`, both thesis dataset trees and
`git log`.

### 2.1 There is no machine learning

| Searched for | Result |
|---|---|
| `randomforest`, `sklearn`, `scikit-learn`, `lightgbm`, `xgboost`, `import torch`, `keras`, `tensorflow` across `backend/app`, `backend/tests`, `scripts` | **One match**, a comment in `historical_strategy_research.py:23` citing López de Prado 2018 |
| `backend/requirements/runtime.in` | `fastapi`, `uvicorn`, `pydantic-settings`, `sqlalchemy`, `alembic`, `pandas==2.3.3`, `numpy==2.5.1`, `httpx`, `python-multipart`, `apscheduler`, `psycopg`, `redis`, `pypdf`. **No ML library** |
| `backend/app/ai/` | Contains `system_prompt.py` only — an LLM prompt, not a model |
| Installed in `backend/.venv` | `pandas`, `numpy`, `sqlalchemy`, `fastapi`. **No `scipy`**, no `sklearn`, no `pyarrow` |

The brief's premise — "the existing project has involved a Random Forest-based
machine-learning approach, technical features, historical market analysis" — is **not
supported by the repository**. The historical market analysis and backtesting infrastructure
are real and good. The ML is not there. This changes the research plan materially: there is no
E0 incumbent to beat, no feature pipeline to extend, and the first increment of work is a
baseline, not an architecture.

### 2.2 What is there, and which parts are reusable

`docs/MODULE_STATUS.md` reports 15 live modules (13,115 lines) and 55 legacy modules (20,681
lines). The live research surface is roughly 5,100 lines across seven files.

| Asset | Where | Reusable for this programme? |
|---|---|---|
| **Purge + embargo machinery** | `historical_strategy_research.py:31`, `558–660`. `PURGE_SESSIONS = 75` derived from the longest grid lookback; genuine purged walk-forward with an equal embargo before an untouched final holdout; **raises rather than reporting a contaminated result** when a series is too short | **Yes — the single most valuable asset in the repo.** Generalise from per-symbol to cross-sectional; the design discipline carries over intact |
| **Execution model** | `backtesting/engine.py:137–183`; `docs/DSE_EXECUTION_MODEL.md`. Next-open fills, adverse slippage on both sides, integer lot sizes via `minimum_quantity`, `MAX_VOLUME_PARTICIPATION = 5%`, tick ladder, circuit bands, queue-ahead penalty, partial fills | **Yes for assumptions, no for structure.** The engine is single-symbol and binary in-market/out-of-market. Cross-sectional ranking needs an N-name portfolio allocator it does not have |
| **Cost assumptions** | `BASELINE_FEE_PERCENT = 0.40`, `BASELINE_SLIPPAGE_PERCENT = 0.25` → **1.30% round trip**; `FEE_SCENARIOS` 0.10/0.40/0.75; `SLIPPAGE_SCENARIOS` 0.00/0.10/0.25/0.50 | **Yes, unchanged.** Reuse the scenario grid verbatim so results are comparable with the existing four strategies |
| **Dataset provenance and hashing** | `validate_and_load_dataset()`; content hashing of code hash + parameter hash + dataset SHA-256 | **Yes.** Every experiment artefact should carry the same triple |
| **Deterministic strategy engines** | `absolute_momentum_filter.py`, `cross_sectional_momentum.py`, `defensive_low_volatility.py` | **Yes, as rule-based baselines (E1).** §5/RQ1 shows why `cross_sectional_momentum` underperformed: the sign is wrong on DSE |
| **Watchtower** | `watchtower.py`, `watchtower_cli.py`; robust median/MAD ranking of ~636 instruments | Partly. Its anomaly statistics are a candidate feature source, but all 636 instruments currently carry `CORPORATE_ACTION_CHECK_REQUIRED` |
| **Risk engine** | 18 pre-trade rejection codes, fail-closed kill switch | Later, for the decision layer. Not needed for forecasting research |
| **Missing entirely** | — | Feature pipeline, label construction, cross-sectional universe builder, out-of-fold prediction store, model registry, calibration, IC/ICIR metrics, Deflated Sharpe, CPCV, ranking losses |

### 2.3 The existing result this programme has to beat

`README.md`, four rule-based strategies on a 10-name blue-chip universe, 2013–2026, with fees,
slippage, integer lots and next-open execution:

| Strategy | Annualised % | Max DD % | Sharpe (rf = 8%) | Breakeven rf % |
|---|---|---|---|---|
| Quarterly rebalanced equal weight | 7.13 | −42.43 | −0.053 | 7.13 |
| Equal-weight buy & hold | 6.77 | −42.12 | −0.080 | 6.77 |
| Absolute momentum filter | 6.68 | −43.18 | −0.106 | 6.68 |
| Cross-sectional momentum | 4.38 | −67.58 | −0.195 | 4.38 |
| Defensive low-volatility | 3.84 | −47.93 | −0.260 | 3.84 |

All four underperformed buy-and-hold, and nothing clears a ~7.1% hurdle. Zero-cost reruns
return 7.67%, 7.40% and 5.40% — still short. **The 8% risk-free rate is an unverified
placeholder**, which is why `breakeven_risk_free_percent` is the column that matters.

Two observations the README does not draw, which §5 explains:

- `cross_sectional_momentum` was the *worst* performer with a −67.6% drawdown. That is not bad
  luck. Cross-sectional momentum has a **negative** information coefficient on DSE in every
  year of the development era. The strategy was long the wrong leg.
- `defensive_low_volatility` ranked last on return, yet low volatility is by a wide margin the
  **strongest cross-sectional signal** in the panel. The signal was right and the
  implementation lost it — almost certainly to the 10-name survivor universe, which has no
  cross-sectional dispersion left to rank. This is directly testable and is **E1b** in the
  matrix.

---

## 3. Data audit

Everything in §3–§6 was computed read-only with `pandas` 2.3.3 in `backend/.venv`. No file in
the repository was modified. Scripts are in the session scratchpad, not the repo.

### 3.1 Which dataset to use — and which not to

| File | Rows | Symbols | Range | Dup `(sym, date)` keys | Nulls | Verdict |
|---|---|---|---|---|---|---|
| `01_Main_Historical_Datasets/Mendeley_DSE_Historical_Prices_1999_to_2025_Adjustment_Unknown.csv` | **1,523,921** | **534** | 1999-01-02 → 2025-04-08 | **68,739** (132,641 rows, 419 symbols, 190 dates) | 2 | **Do not use as primary** |
| `02_Adjusted_Data/Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv` | **1,080,313** | **486** (482 equities + 4 index codes) | 2012-10-01 → 2026-01-22, 3,173 sessions | **0** | **0** | **Use this** |
| `03_Unadjusted_Data/Mendeley_DSE_Historical_Prices_Unadjusted_2012_to_2026.csv` | 1,073,053 | 486 | 2012-10-01 → 2026-01-22, 3,172 sessions | 0 | 0 | Use for corporate-action detection only |
| `06_Index_Data/Mendeley_DSEX_...csv` | — | 00DSEX | 2012-10-01 → 2026-01-22 | — | — | Use for market-state features |
| `data/research_datasets/fifteen-symbol-t2-extension-*.jsonl` | 93,774 lines | 15 | 2012-10-01 → 2026-01-22 | — | — | The repo's governed subset. **Too small and survivor-selected** |

The brief's "1,523,921 observations, 529 symbols, 1999–2025" matches the first file's row count
exactly (symbol count is 534, not 529). **That file is the wrong one to build on**, for three
reasons:

1. **68,739 duplicate `(symbol, date)` keys**, affecting 132,641 rows — 8.7% of the file —
   concentrated in **2022 (85,169 rows) and 2023 (46,928 rows)**, i.e. precisely the
   floor-price period. 127,816 rows are exact full-row duplicates, but **4,757 of 63,902
   duplicate groups carry conflicting closes**, so this is genuine ambiguity, not harmless
   repetition. Deduplicating requires a rule you cannot justify from the data.
2. **Adjustment status is unknown** — it is in the filename. Given §3.2, that is disqualifying.
3. Its pre-2007 coverage is thin and structurally different: 52 symbols in 1999 rising to 113
   by 2006, then **139 new first-observations in 2007 alone** — a source change, not 139 IPOs.

**Recommendation: `02_Adjusted_Data` is the research dataset.** 1,080,313 rows, 482 equities,
3,173 sessions, zero duplicate keys, zero nulls, median 334 names per session, and never fewer
than 226. The 1999–2025 file should be used only as a **delisting-evidence source** (§3.4),
which is the one thing it has that the adjusted file does not.

**Governance consequence, stated plainly.** The adjusted file is *raw and ungoverned*. The
repository's provenance regime — `validate_and_load_dataset()`, tier-2 dispositions, human
decision IDs, audit event IDs, `contributing_sources` — currently covers only the 15-symbol
JSONL subsets. Moving to the 482-name panel means either extending that regime to it, or
declaring the ML research stream explicitly outside it. **Choose deliberately and write it
down.** Silently stepping outside your own governance is the kind of thing a thesis defence
finds.

### 3.2 Corporate actions dominate, and the adjustment is not cosmetic

Merging adjusted and unadjusted on `(Date, Ticker)` — 1,073,050 matched rows:

| Relative difference in close | Share of rows |
|---|---|
| Identical (< 1e-9) | 61.51% |
| > 1% | **38.04%** |
| > 10% | **24.22%** |
| > 50% | **2.96%** |

**296 of 486 tickers** have more than 1% of their days materially different. This confirms
`README.md`'s open problem #1 quantitatively: bonus shares and stock dividends are constant on
DSE, and an unadjusted series is not usable for return-based research. It also means the
adjusted series is carrying someone else's adjustment factors, unverified — which belongs in
the limitations section as a first-order threat, not a footnote.

### 3.3 The floor-price regime destroyed 18 months of the sample

Share of stock-days with exactly zero return, all equities in the adjusted panel:

| Year | Zero-return % | Cross-sectional return SD % | DSEX return % | DSEX annualised vol % |
|---|---|---|---|---|
| 2017 | 11.5 | 2.20 | +24.0 | 9.2 |
| 2018 | 12.2 | 2.58 | −13.8 | 11.0 |
| 2019 | 12.1 | 8.31 | −17.3 | 11.7 |
| 2020 | **25.5** | 9.97 | +21.3 | **22.6** |
| 2021 | 14.5 | 3.37 | +25.1 | 15.0 |
| 2022 | **25.8** | 7.57 | −8.1 | 11.1 |
| 2023 | **51.0** | 2.44 | +0.6 | **3.2** |
| 2024 | 13.1 | 2.98 | −16.5 | 16.2 |
| 2025 | 14.6 | 2.78 | −6.7 | 11.9 |

Monthly, through the transition:

| Month | 2022-07 | 08 | 09 | 10 | 11 | 12 | 2023-06 | 2023-12 | 2024-01 | 2024-02 |
|---|---|---|---|---|---|---|---|---|---|---|
| Zero-return % | 10.2 | 21.1 | 34.3 | **55.0** | **65.3** | **65.6** | 49.5 | 50.6 | 31.7 | **11.2** |

Read that row carefully. For roughly eighteen months, **between a half and two-thirds of every
stock-day in the market had no price change at all**, and DSEX annualised volatility fell to
3.2% — a sixth of its 2020 level. This is not a volatility regime. It is an *absence of price
discovery*, administratively imposed.

Three consequences that govern the entire research design:

- **Any volatility-based regime detector will label this period "calm".** Realised volatility
  was genuinely near zero because prices could not move. Sikder (2026) reports exactly this:
  the HMM "systematically misclassifies extended floor-price trading freezes as low-risk rather
  than as market stress." Your data predicts that failure independently. **Do not build the
  HMM.** Use a known-date administrative-state indicator — the dates are public.
- **Labels in this window are censored, not noisy.** A 20-session forward return computed
  across Nov 2022 is mostly a measurement of the floor, not of the asset.
- **This independently corroborates external work.** Sabiq (SSRN 7710099) reports floor
  removal cutting zero-return days by **49 percentage points**; the panel here shows **54**
  (65.6% → 11.2%). Two independent measurements, same phenomenon. Use both.

### 3.4 Survivorship, listings and suspensions

In the adjusted 2012–2026 panel:

- **Staggered entry exists**: 261 tickers present at the file's first session, then 17, 19, 14,
  11, 11, 12, 10, 9, 24, 19, 7, **35 (2024)**, **32 (2025)** new first-observations.
- **Exit barely exists**: last observation falls in 2020 for 1 ticker, 2022 for 1, 2023 for 1,
  2024 for 3, 2025 for 49, and **2026 for 427**. Only 248 tickers span both the first and last
  session.
- So the adjusted panel is **survivor-biased on the delisting side but not on the listing
  side.** That is better than the 15-symbol subset (where `README.md` correctly notes all 15
  share an identical window) and worse than a point-in-time universe.
- The 1999–2025 file *does* carry delisting evidence — 12 symbols last trade in 2008, 38 in
  2009, 13 in 2010, 6 in 2011, and 2–9 per year thereafter, against 421 still live in 2025.
  **Use it to bound the magnitude of the bias** even if it is not the primary dataset.
- **Suspensions are the norm, not the exception.** **239 of 482 tickers** have more than 60
  trading sessions missing *inside their own first-to-last span*; the median ticker is missing
  60; the 90th percentile 230; the maximum **1,697** sessions — more than half the sample. Any
  feature with a rolling lookback must handle internal gaps explicitly, and a 20-session
  forward label must assert that the exit session exists.
- **A 67-day total market closure**: the panel jumps from **2020-03-25 to 2020-05-31**. No
  label may span it. The next largest calendar gaps are routine 10–11 day religious holidays.

`README.md` open problem #3 — no point-in-time DSEX/DSE30 membership source — remains the
binding constraint and is unchanged by this review. **Report the bias; do not claim to have
removed it.**

### 3.5 Liquidity and executability

Median daily turnover per ticker (close × volume), adjusted panel: 10th percentile **436,311
BDT**, median **3,079,934 BDT**, 90th percentile **13,013,141 BDT**. **107 of 482 tickers**
have a median below 1,000,000 BDT/day (roughly USD 8,000). This is a thin market and a
liquidity filter is not optional.

Median investable names per session under a 20-session average-daily-value filter:

| Year | 2012 | 2014 | 2016 | 2018 | 2020 | 2021 | 2022 | **2023** | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|
| ADV ≥ 1M BDT | 182 | 222 | 232 | 260 | 293 | 340 | 354 | **190** | 322 | 321 |
| ADV ≥ 5M BDT | 88 | 131 | 139 | 158 | 205 | 258 | 232 | **128** | 187 | 180 |

The cross-section is wide enough for ranking throughout — **128 to 258 names at ADV ≥ 5M** —
but note the 2023 contraction: the floor regime nearly halved the investable universe at the
same time as it destroyed the labels.

**Executability inside the ADV ≥ 5M filter is better than feared**, which matters for the
brief's §14 concern:

| Check | Share of liquid stock-days |
|---|---|
| Next session's volume = 0 | **0.057%** |
| Next session's row absent entirely (halt/suspension) | **0.03%** |
| Locked day, high = low | **2.43%** |
| Next open gapping beyond ±9.5% | 0.28% |

So next-open execution — the repository's existing convention — is defensible *within the
liquid universe*. It is **not** defensible on the full 482-name panel, where 107 names trade
under 1M BDT/day. The liquidity filter is what makes the execution assumption honest.

### 3.6 Circuit bands censor the dependent variable

This is the finding the brief does not anticipate and that most constrains what any model can
learn. Distribution of daily returns in the liquid development universe:

| Return quantile | 0.1% | 1% | 5% | 50% | 95% | 99% | 99.9% |
|---|---|---|---|---|---|---|---|
| Value | **−10.00%** | −6.96% | −3.76% | 0.00% | +4.88% | +9.52% | **+10.26%** |

And the mass sits at discrete band edges:

| Daily return within 0.2pp of … | Share of liquid stock-days |
|---|---|
**Correction (2026-11-29).** An earlier version of this section read a cluster of returns near
±2.00% as a circuit tier pinning 7.6% of liquid stock-days. **That was wrong.** Those rows span
prior closes from 4.57 to 8,389 BDT with a median of 26 BDT, and their price changes are
ordinary integer multiples of the 0.10 BDT tick (1×, 2×, 3×, …). The cluster is the probability
mass of a bell-shaped return distribution inside a 0.3pp-wide sampling window on a discrete
price grid — not a limit. Reproduce with `docs/research/diagnostics/08_measure_circuit_bands.py`.

The real limit **is** tiered by price level, and the 99.5th percentile of |daily return| by
prior-close bucket recovers DSE's published table to within 0.05pp:

| Prior close (BDT) | p99.5 of \|return\| | p99.9 | Implied tier | Observations |
|---|---|---|---|---|
| < 50 | 9.94% | 16.67% | 10% | 596,195 |
| 50–100 | 9.96% | 12.14% | 10% | 121,370 |
| 100–200 | 9.97% | 12.74% | 10% | 75,507 |
| 200–500 | **8.74%** | 11.43% | **8.75%** | 45,948 |
| 500–1,000 | **7.50%** | 10.08% | **7.50%** | 14,306 |
| 1,000–2,000 | **6.30%** | 10.00% | **6.25%** | 11,741 |
| > 2,000 | 10.00% | 18.29% | not resolvable | 3,340 |

This table is implemented as `censoring.band_limit()` and is the basis of the `c_band` flag.

The censoring that actually bites is **locked days**, where high = low and no price formed at
all:

| Year | 2012 | 2015 | 2018 | **2020** | 2021 | **2022** | **2023** |
|---|---|---|---|---|---|---|---|
| Zero return % | 6.4 | 12.8 | 12.2 | **25.5** | 14.5 | **25.8** | **51.0** |
| High = Low % | 2.89 | 2.07 | 2.32 | **17.47** | 6.88 | **17.88** | **49.67** |
| At band tier % | 0.39 | 0.37 | 0.53 | 1.03 | 0.94 | 0.57 | 0.58 |

Locked days run at 2.1–2.9% in a normal year and reach **49.67% in 2023** — the market
effectively stopped forming prices. In the liquid ADV ≥ 5M universe the surviving censoring is
milder (6.7% of valid labels, since the universe gate already excludes band-locked entry days),
but the 2023 figure is why the floor era cannot be pooled with the rest of the sample.

**This reframes the whole problem.** A standard supervised setup treats the realised return as
the truth and the model's error as its own failure. On DSE, for a large minority of
observations, the realised return *is not the truth* — it is a censored observation of a latent
return. That is a missing-data problem with a known mechanism, and it is the most scientifically
interesting thing in this dataset. See §9.

---

## 4. The paper that changes the plan

**Sikder, Md. Shakil (2026). *Regime Dependent Machine Learning and the Limits of Algorithmic
Trading in the Dhaka Stock Exchange.* Research Square preprint, posted 4 November 2026, under
review, CC BY 4.0. DOI `10.21203/rs.3.rs-11137245/v1`.**

Design: three independently constructed panels — a deliberately selected 12-stock Fixed panel,
an independently sampled 6-stock Random panel, and a 24-stock Scope-Expansion panel — totalling
42 securities across 17 sectors. Five forecasting models (naive random walk, AR(1)/Ridge,
Linear SVR, LightGBM, LSTM) in pooled and regime-as-feature specifications. Leakage-safe
walk-forward validation. Diebold–Mariano tests, nested ablation, SHAP. A regime-conditioned
trading strategy backtested under an itemized DSE cost structure and a liquidity constraint.
Deflated Sharpe Ratio, an out-of-sample validation split, and a stationary block bootstrap. An
alternative non-HMM regime detector as a replication.

Findings, verbatim in substance:

- **No model significantly outperforms the naive benchmark on any panel.**
- **LightGBM is significantly worse than naive on all three panels independently.**
- **The regime-conditioned strategy loses the majority of capital on all three panels.**
- **No strategy demonstrates statistically defensible skill** under DSR, the OOS split or the
  block bootstrap.
- **The HMM systematically misclassifies extended floor-price trading freezes as low-risk
  rather than as market stress.**
- Conclusion: consistent with weak-form efficiency; caution against assuming regime-aware
  machine learning transfers cleanly to a frontier market with an active price-floor mechanism.

**What this does to your proposal.** RQ3 as posed — "is market-regime-conditioned knowledge
transfer useful?" — is no longer an open question on DSE at small scale. It has been tested
with more models than you proposed for Stage 1, with better statistical hygiene than most
published DSE work, and it failed comprehensively. Proceeding as if it were open is not
defensible.

**What it does not close.** Five things, and they are your opening:

1. **Scale.** 42 securities across 17 sectors versus the **482-name, 3,173-session panel** you
   hold. Sikder's own framing is per-security short-horizon forecasting; a 128–258-name daily
   cross-section is a different statistical object with a different power profile.
2. **Objective.** Sikder forecasts returns and tests against a naive random walk via
   Diebold–Mariano — a *time-series* forecasting objective. **Cross-sectional ranking is never
   tested.** Poh et al. (JFDS 2021) show ranking objectives beat regression precisely because
   they discard the level and keep the ordering, which is what a long-only portfolio actually
   consumes. This is the single largest gap.
3. **Regime representation.** Sikder uses an HMM, finds it mislabels the floor, and replicates
   with one alternative detector. Nobody has used the **publicly dated administrative state**
   — floor imposed July 2022, progressively lifted from late 2023 through early 2024 — as a
   known exogenous indicator. A detector that fails at a task does not prove the task is
   impossible when the ground truth is on the regulator's website.
4. **Censoring.** Nobody treats the floor or the circuit bands as a **censoring mechanism on
   the label**. Sikder treats the floor as a misclassified regime. §3.6 says it is a
   missing-data problem.
5. **Distillation.** Not tested at all.

**Use it, do not avoid it.** A thesis that cites D1 prominently, replicates its null on a
10× larger panel, and then shows which of the five gaps above does or does not change the
answer is a stronger and more honest piece of work than one that discovers the same null
independently. Replication of a three-week-old null result on an order of magnitude more data
is a genuine contribution in a field with as little of it as frontier-market ML.

---

## 5. The six research questions, answered on your data

All measurements: adjusted panel, **development era 2012-10-01 → 2023-12-31 only**. Nothing
after 2023-12-31 was computed, inspected or touched, so the proposed final holdout
(2024-02-01 → 2026-01-22) remains genuinely untouched. Universe: 20-session ADV ≥ 5,000,000
BDT, all nine signals and both forward returns non-missing → **406,481 stock-days, 2,542
sessions, 401 tickers, median 149 names per session.** Dates with fewer than 30 names are
dropped. All signals are strictly backward-looking.

### RQ1 — Does heterogeneous teacher knowledge contain additional useful information?

**Mostly no. There are about three orthogonal axes, not six.**

Daily cross-sectional Spearman IC against forward returns. *t* uses an effective sample size of
`n_dates / h` to account for overlapping labels.

| Signal | IC (h=5) | *t* | IC (h=20) | SD | *t* | Days positive (h=20) |
|---|---|---|---|---|---|---|
| **Low volatility** (−20d σ) | **+0.0815** | **+9.34** | **+0.0986** | 0.187 | **+5.93** | **71.0%** |
| Mean range (20d, H−L)/C | −0.0825 | −9.03 | **−0.1024** | 0.192 | **−5.99** | 29.6% |
| 20d momentum | −0.0466 | −5.26 | **−0.0617** | 0.180 | −3.85 | 38.5% |
| Distance from 50d MA | −0.0555 | −6.11 | **−0.0667** | 0.187 | −4.02 | 37.9% |
| 60d momentum | −0.0391 | −4.48 | **−0.0576** | 0.190 | −3.41 | 40.8% |
| 120d momentum | −0.0397 | −4.75 | **−0.0577** | 0.179 | −3.63 | 37.6% |
| 5d reversal (−5d return) | +0.0401 | +4.78 | +0.0340 | 0.174 | +2.20 | 56.9% |
| Zero-return share (20d) | +0.0264 | +3.25 | +0.0311 | 0.185 | +1.90 | 56.6% |
| Amihud illiquidity (20d) | −0.0097 | −1.39 | +0.0165 | 0.153 | +1.22 | 55.3% |

Two results worth stopping on.

**Cross-sectional momentum is reversal on DSE.** Every trend signal has a *negative* IC at both
horizons, and 60-day momentum is negative in **ten of eleven** development years (2013 −0.040,
2014 **+0.011**, 2015 −0.010, 2016 −0.058, 2017 −0.034, 2018 −0.041, 2019 −0.047, 2020 −0.072,
2021 **−0.144**, 2022 −0.071, 2023 **−0.131**). This is the mechanical explanation for the
−67.58% drawdown on `cross_sectional_momentum` in `README.md`. It is also a legitimate finding
in its own right: the global cross-sectional momentum premium does not appear in DSE over this
period, and reverses.

**Low volatility is the dominant signal, and it is a known factor.** +0.0986 at h=20, *t* ≈
5.9, positive in **all eleven** years (range +0.051 in 2018 to +0.174 in 2022). Mean range is
the same factor with the sign flipped (IC correlation **−0.95**). This is the emerging-market
volatility effect of Blitz, Pang & van Vliet (*Emerging Markets Review* 16, 2013) — flat to
negative risk–return relation in EM equities. **The null hypothesis for your entire thesis
should therefore be: "any measured ML gain is an exposure to the low-volatility effect, not a
forecasting gain."** That hypothesis has to be tested explicitly, by regressing model returns
on a low-volatility portfolio, not assumed away.

Now the complementarity test. Correlation of the *daily IC time series* between signals (h=20),
which measures whether two signals are useful at the same times:

| | mom20 | mom60 | mom120 | rev5 | lowvol | ma50 | zret | amihud | rng20 |
|---|---|---|---|---|---|---|---|---|---|
| **mom20** | 1.00 | 0.64 | 0.46 | −0.43 | −0.30 | **0.88** | −0.19 | 0.14 | 0.22 |
| **mom60** | 0.64 | 1.00 | **0.74** | −0.31 | −0.28 | **0.81** | −0.29 | −0.04 | 0.26 |
| **mom120** | 0.46 | 0.74 | 1.00 | −0.22 | −0.29 | 0.61 | −0.37 | −0.03 | 0.28 |
| **rev5** | −0.43 | −0.31 | −0.22 | 1.00 | −0.00 | −0.47 | 0.01 | −0.00 | 0.06 |
| **lowvol** | −0.30 | −0.28 | −0.29 | −0.00 | 1.00 | −0.31 | 0.26 | −0.56 | **−0.95** |
| **ma50dist** | 0.88 | 0.81 | 0.61 | −0.47 | −0.31 | 1.00 | −0.24 | 0.09 | 0.26 |
| **zret20** | −0.19 | −0.29 | −0.37 | 0.01 | 0.26 | −0.24 | 1.00 | 0.04 | −0.22 |
| **amihud20** | 0.14 | −0.04 | −0.03 | −0.00 | −0.56 | 0.09 | 0.04 | 1.00 | 0.58 |
| **rng20** | 0.22 | 0.26 | 0.28 | 0.06 | −0.95 | 0.26 | −0.22 | 0.58 | 1.00 |

**Reading.** Nine signals collapse to three families: **trend** (mom20/mom60/mom120/ma50dist,
pairwise 0.46–0.88), **risk** (lowvol/rng20/amihud, 0.56–0.95 in absolute value), and
**short-term reversal** (rev5, correlated −0.43 to −0.47 with trend but **−0.00** with lowvol —
the one genuinely independent axis). Zero-return share sits weakly with risk (0.26).

**Answer to RQ1.** There is real complementarity, but its dimension is about three, it is
already visible at the *signal* level, and one feature matrix containing all three families
gives a single model access to all of it. Nothing here suggests that training six different
*algorithms* on the same features produces a fourth axis. Algorithmic diversity is not
informational diversity, and the brief's own rule 3 says not to assume otherwise. **The
measurement says: do not assume it.**

### RQ2 — Can knowledge distillation improve a trading model?

**Not testable yet, and the prior should be low.** There is no Random Forest to improve on
(§2.1), so the question as posed has no incumbent. On the general question, three pieces of
evidence point the same way:

- Stanton et al. (NeurIPS 2021): students do not reliably acquire teacher behaviour, and
  closer teacher-matching does not reliably improve generalization.
- The multi-teacher time-series literature is almost entirely 2025–26 preprints, and its gains
  are measured against **single-model baselines rather than against the teacher ensemble**
  (D10). One such paper's student beat its teacher *without* distillation — the gain was
  architectural. A tabular-distillation preprint reports the soft-label machinery adding **no
  measurable benefit** to a gradient-boosted student on clean low-dimensional data.
- With three orthogonal axes and 127 independent periods, the ceiling on any ensemble-over-best-
  single improvement is small, and the floor on detecting it is |ΔIC| ≈ 0.034.

The comparison that matters (E4 static ensemble vs. E7/E8 distilled student) is genuinely open
in the literature. It is worth one well-powered experiment **after** E2 passes. It is not worth
a six-teacher architecture.

### RQ3 — Is market-regime-conditioned knowledge transfer useful?

**Signal usefulness is genuinely regime-dependent — but it varies in magnitude, not sign, which
caps the payoff of conditioning.** And see §4: the question has just been answered negatively
on DSE with an HMM.

Mean IC by year, h=20:

| Signal | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 60d momentum | −0.040 | +0.011 | −0.010 | −0.058 | −0.034 | −0.041 | −0.047 | −0.072 | **−0.144** | −0.071 | **−0.131** |
| Low volatility | +0.070 | +0.102 | +0.055 | +0.114 | +0.063 | +0.051 | +0.160 | +0.059 | +0.104 | **+0.174** | +0.120 |
| 5d reversal | +0.024 | −0.008 | +0.031 | +0.035 | +0.053 | +0.029 | +0.022 | +0.044 | +0.045 | +0.047 | +0.051 |
| Zero-return share | −0.022 | +0.022 | −0.047 | +0.082 | +0.029 | −0.016 | +0.022 | +0.050 | +0.007 | **+0.100** | **+0.110** |

Magnitudes move by a factor of three (momentum −0.010 to −0.144; low volatility +0.051 to
+0.174), but **every signal keeps its sign in almost every year**. A regime-conditional weight
therefore mostly *rescales* a static weight; it does not flip it. A static ensemble with
shrunk weights captures most of the available value, which is why the gating network is low on
the priority list.

One genuinely regime-specific effect: **zero-return share jumps to +0.100 and +0.110 in 2022
and 2023** against a long-run +0.031. During the floor period, "how often has this stock been
pinned" became a real signal — stocks stuck at the floor were the ones that later moved. That
is an artefact of the administrative regime, it will not recur, and a model that learns it will
mis-generalise. **It is also exactly why a known-date administrative-state indicator beats a
learned detector**: with the indicator you can *exclude* the window deliberately; with an HMM
you cannot even see it (§3.3).

**Answer to RQ3.** Yes, teacher usefulness varies by regime; no, that does not make
regime-conditioned transfer worth building. Replace it with: a known-date administrative-state
flag, era-stratified reporting, and shrunk static weights.

### RQ4 — Can teacher disagreement provide useful information?

**No, as a reliability signal. Marginally, as a volatility signal.**

Constructing cross-sectional percentile ranks of the three family representatives
(mom60, rev5, lowvol) and taking their standard deviation per stock-day as disagreement:

| Disagreement quintile | Mean |forward 20d return| | Mean forward 20d return | n |
|---|---|---|---|
| 1 (lowest) | 8.08% | +0.14% | 83,666 |
| 2 | 7.91% | +0.26% | 83,665 |
| 3 | 7.78% | +0.13% | 83,665 |
| 4 | 8.10% | +0.13% | 83,665 |
| 5 (highest) | **10.79%** | +0.23% | 83,666 |

And at date level, with the consensus signal's own IC as the reliability measure:

| Measure | Value |
|---|---|
| Consensus IC on high-disagreement dates | **+0.0458** (n = 1,297) |
| Consensus IC on low-disagreement dates | **+0.0591** (n = 1,297) |
| **corr(date-level disagreement, date-level IC)** | **−0.002** |

**Answer to RQ4.** Disagreement predicts *dispersion* — only in the top quintile, 10.79% versus
~8% — and tells you nothing about whether the signal will work. A correlation of −0.002 with
realised IC is not a weak relationship; it is the absence of one. The date-level IC difference
(+0.046 vs +0.059) points the expected way but is small against an IC standard deviation of
0.19.

This is independently confirmed by Sanderink (arXiv:2603.13252), which finds cross-sectional
uncertainty ranks *stock-level* error risk but that aggregated per-stock uncertainty is **not a
reliable detector of regime-wide model failure.** Two measurements, same conclusion.

**Where disagreement belongs:** in position sizing and an abstention gate, as a volatility
proxy, where its top-quintile effect is real. **Not** in the distillation loss, not as a
teacher weight, and not as evidence of anything about model reliability.

### RQ5 — Can the student outperform the teachers?

**Possible, but if it happens you must rule out regularisation before claiming knowledge
transfer.** Furlanello et al. (ICML 2018) show identically-parameterised self-distilled
students outperform their teachers, which means "student beat teacher" is evidence of
*regularisation*, not transfer. Stanton et al. (2021) show fidelity and generalization come
apart. The required control is cheap and is **E5** in the matrix: a direct student with
equivalent regularisation strength and an equivalent effective label-smoothing level. If the
distilled student's advantage survives that control, it is real; if not, you have measured a
temperature parameter.

### RQ6 — Is online or adaptive learning viable for DSE?

**No, and it is the wrong tool for the two breaks this market actually has.**

DSE's structural breaks over 2012–2026 are: a 67-day total closure (2020-03-25 → 2020-05-31), an
18-month administrative price floor (≈Aug 2022 → Jan 2024), and an August 2024 political
transition (Sarwar et al. 2026 test for a break there and find none in return dynamics, with
post-transition rejection rates falling only because of lower test power). **All three have
publicly known dates.** A drift detector exists to find breaks you cannot see. You can see
these.

Against that, adaptive learning on 127 independent periods adds: a second layer of
hyperparameters tuned on the same data, retraining triggers that are themselves fitted,
rollback logic, and a contamination surface where each retrain re-reads data already used for
selection. The brief's own §20 asks "how can adaptive learning cause catastrophic
degradation?" — the answer on this dataset is that it provides many more ways to overfit than
to adapt.

**Answer to RQ6.** Periodic refit on a fixed, pre-declared annual schedule with the refit date
frozen before results are seen. No drift detector, no online distillation, no incremental
learning, no teacher replacement. Revisit only if E2 and E4 both pass and a documented
performance decay across eras is observed.

---

## 6. Statistical power is the binding constraint

| Horizon | Sessions | Non-overlapping periods | Name-periods |
|---|---|---|---|
| 1 day | 2,668 | 2,668 | ~400,000 |
| 5 days | 2,668 | 533 | ~80,000 |
| **20 days** | 2,668 | **133** (127 in the IC sample of 2,542 dates) | ~20,000 |

With observed SD(IC) ≈ 0.19 and 127 independent 20-session blocks:

| Bar | Required |IC| |
|---|---|
| *t* = 2.0 (conventional) | **0.034** |
| *t* = 3.0 (Harvey, Liu & Zhu 2016, given data mining) | **0.051** |

Against that bar, of nine candidate signals: **low volatility (+0.099) and mean range (−0.102)
clear *t* = 3; trend signals (−0.058 to −0.067) clear *t* = 2 and sit at the edge of *t* = 3;
reversal (+0.034), zero-return share (+0.031) and Amihud (+0.017) do not clear *t* = 2
reliably.** One factor, measured two ways, is all that is robustly there.

**Implications, non-negotiable:**

- The brief's 12-cell matrix is not runnable honestly. Each cell is a trial; 12 trials against
  127 periods, with threshold tuning inside each, puts the expected best-in-sample result well
  above the true effect. `DSE_DISTILLATION_EXPERIMENT_MATRIX.md` cuts it to **7 cells with
  hard gates** and a pre-declared trial budget.
- **The Deflated Sharpe Ratio is mandatory, not optional**, and the trial count fed into it
  must include every configuration you ran, including abandoned ones.
- Prefer the **5-session horizon for model selection** (533 independent periods, 4× the power)
  and reserve the 20-session horizon for the economic evaluation that matches your rebalance
  interval. State both; do not select on 20 and report on 5.

---

## 7. Architecture comparison

Priority: **1 = build now**, **5 = do not build**.

| # | Architecture | Complexity | Expected benefit on DSE | Main risk | Compute | Scientific contribution | DSE suitability | Priority |
|---|---|---|---|---|---|---|---|---|
| 1 | **Rule-based baselines** (existing three engines, re-run on the 482-name panel with the liquidity filter) | Very low — code exists | Establishes whether `defensive_low_volatility`'s poor return was the signal or the 10-name universe. §5 says the signal is the strongest in the panel | None | Minutes, CPU | Low alone; **essential as the control** | High | **1** |
| 2 | **Single calibrated gradient-boosted ranker** (LightGBM LambdaRank, ~15 features in 3 families) | Low | The realistic ceiling. Poh et al. (JFDS 2021) support ranking over regression; LambdaMART first on most metrics | Learns the 2022–23 floor artefact; overfits via feature selection | ~minutes/fold, CPU | Moderate: first cross-sectional ranking study on DSE at this scale | **High** | **1** |
| 3 | Existing Random Forest | — | **Does not exist** (§2.1) | — | — | — | — | n/a |
| 4 | **Static calibrated ensemble** (rank-average of a linear model, the ranker, and the low-vol rule, shrunk weights) | Low | Small and real. §5's three-axis structure is what an ensemble exploits; variance reduction is the honest mechanism | Needs ΔIC > 0.034 to be detectable at all | Negligible above #2 | Moderate: the correct baseline the distillation literature usually omits | High | **2** |
| 5 | **Directly trained student** (same architecture as the distilled student, real labels only) | Low | The control that makes any distillation claim interpretable (Furlanello et al. 2018) | Omitting it invalidates the whole programme | Same as #2 | **None alone — but mandatory** | High | **2** |
| 6 | **Censored-label distillation under privileged information** (§9) | Medium | The one mechanism that does something an ensemble cannot: repairs the censored 25% of labels | Privileged teacher leaks future information if the protocol slips. Needs the §9 firewall | Low — two tree models | **High. Novel for DSE; novel as a framing anywhere** | **High** | **3 (gated)** |
| 7 | **Teacher–student distillation, conventional** (3 teachers → 1 student, soft targets) | Medium | Low. §5/RQ1 caps complementarity at three axes; D10 shows the literature has not demonstrated a gain over the ensemble | Reproduces an ensemble at twice the complexity; underpowered to tell the difference | Low | Moderate — it fills a real gap in the literature *if* run against #4 | Moderate | **3 (gated)** |
| 8 | **Regime-conditioned distillation** (gating network or MoE) | High | **Low.** §5/RQ3: magnitudes vary, signs do not. §4: already a published DSE null | Repeats Sikder's result with more machinery; the HMM/volatility-state trap of §3.3 | Medium | Low — the novelty is gone | **Low** | **4** |
| 9 | **Adaptive teacher/student with drift detection** | Very high | **Negative expected value** (§5/RQ6). Breaks have known dates | Adds overfitting surface and contamination paths; unmeasurable at 127 periods | Medium–high | Low | **Very low** | **5 — do not build** |
| 10 | **Temporal/Transformer teacher** (GRU, TCN, Transformer) | Very high | Low. Sikder's LSTM did not beat naive; TIPS's own finding is that scale does not help | Weeks of work; GPU; no credible power to detect a gain | High, GPU | Low on this data | **Very low** | **5 — do not build** |

---

## 8. What to do about each proposed component

| Brief component | Verdict | Reason |
|---|---|---|
| Teacher A — Random Forest / Extra Trees | **Keep one, not both** | Extra Trees differs from RF only in split randomisation. Not a separate information axis (§5/RQ1). Use RF as a tabular control |
| Teacher B — LightGBM / CatBoost / XGBoost | **Exactly one: LightGBM** | The brief's own instruction. Three boosters on one feature set is the clearest case of algorithmic diversity masquerading as informational diversity. Note Sikder found LightGBM *significantly worse than naive* per-security — your cross-sectional framing is the defence, and it must be stated |
| Teacher C — trend/momentum specialist | **Keep as a rule-based baseline, and flip the sign** | Rule-based experts can participate in output-level transfer (they emit a rank). But cross-sectional trend IC is **negative** on DSE (§5/RQ1), so a momentum teacher as specified is an anti-signal |
| Teacher D — volatility/risk specialist | **Promote it. This is your strongest single model, not a veto layer** | Low volatility is the dominant cross-sectional signal (+0.099, *t* ≈ 5.9, 11/11 years). Treating it as a risk veto discards the best predictor in the panel |
| Teacher E — GRU/LSTM/TCN/Transformer | **Drop for Stage 1–3** | Sikder's LSTM did not beat naive; TIPS reports scale does not help; no GPU; no power to detect a gain. Revisit only after E2 passes with margin |
| Teacher F — regime/state model | **Drop the HMM. Replace with a known-date administrative-state flag** | §3.3 + §4. A volatility-state detector labels the floor period "calm" — the exact documented failure. The real dates are public |
| Student candidates | **LightGBM, one small MLP at most** | A tree student on tabular features; the MLP only if representation-level transfer is attempted, which §8 below advises against |
| Target A — directional probabilities | Secondary | Fine, and calibration is then mandatory (Guo et al. 2017). But a long-only portfolio consumes an ordering, not a probability |
| Target B — return distribution / quantiles | **Keep one piece: a downside quantile** | Full distributional transfer is unjustified at this power. A single low quantile is useful for the sizing gate |
| **Target C — ranking knowledge** | **Primary target** | §3.5 gives 128–258 names per session; Poh et al. (JFDS 2021) show ranking beats regression and that *pairwise* beats listwise on noisy financial data. Make pairwise-vs-listwise an ablation, not an assumption |
| Target D — risk knowledge | Keep, as a second head | Volatility is both the best predictor and the sizing input |
| Target E — teacher disagreement | **Decision policy only** | corr(disagreement, IC) = −0.002 (§5/RQ4). Not an input, not a loss term, not a teacher weight |
| Target F — intermediate representations | **Do not attempt** | The brief's own caution is correct: trees and networks have no shared representation space. Output-level transfer only. Forcing it is the clearest case of mathematics for decoration |
| Regime-aware teacher weighting / gating | **Defer to Stage 5, probably never** | §5/RQ3 + §4 |
| Online/adaptive learning, drift detectors | **Do not build** | §5/RQ6 |

---

## 9. The strongest version of the idea

**Censored-label distillation on an administratively constrained frontier market.**

**The observation.** On DSE a large share of the dependent variable is determined by market
rules rather than by the asset: 17.7% of stock-days have exactly zero return, locked days
(high = low) run at 2.1–2.9% in a normal year but reach **49.67% in 2023**, about 0.4–1.0% of
days sit at the price-tier limit (10% / 8.75% / 7.50% / 6.25%, measured in §3.6), and for
eighteen months 50–66% of all stock-days were pinned by an exchange-wide price floor. The
realised return on those days is a **censored observation of a latent return**, with a *known*
censoring mechanism — the band is a published function of price level, and the floor dates are
public.

**The gap.** Sikder (2026) treats the floor as a regime his HMM mislabels. Sarwar et al. (2026)
and Sabiq (2026) treat it as an efficiency and information-channel question. Nobody treats it
as censoring on the label. And no knowledge-distillation study exists on any frontier market.

**The mechanism, and why only distillation can do it.** Build two models:

- A **privileged teacher** that sees, for each censored stock-day, information unavailable at
  decision time: the subsequent uncensored price path once the band or floor releases, the
  contemporaneous cross-sectional response of uncensored peers, and the censoring indicator
  itself. The teacher's job is not to forecast. It is to **estimate the latent return** that
  the censored label failed to record.
- A **student** restricted to strictly point-in-time features, trained on a mixture of (a)
  realised labels on uncensored observations and (b) the teacher's latent-return estimates on
  censored ones.

This is exactly Lopez-Paz, Bottou, Schölkopf & Vapnik's generalized distillation (ICLR 2016):
the teacher holds privileged information; the student must work without it. And it is the one
configuration where distillation is not a roundabout ensemble — **a static ensemble of
point-in-time models cannot recover a label none of them observed.** The teacher is not a
better function; it is a better *target*.

**Why it is a good thesis contribution.** It is novel for DSE and arguably novel as a framing.
It is cheap — two gradient-boosted models, CPU, minutes. It is falsifiable with a clean
pre-declared criterion. It exploits the one feature of your market that is unusual enough to be
interesting to a reader outside Bangladesh. And it has a genuine negative result available: *if
repairing a quarter of the labels does not improve out-of-sample ranking, that is itself strong
evidence that the predictability is absent rather than merely obscured* — which answers
Sarwar et al.'s weak-form-inefficiency finding with an economic test.

**The leakage danger, and the firewall.** The privileged teacher sees the future by
construction. That is the method, not a bug — but it makes this the single highest-risk design
in the programme. Four non-negotiable rules:

1. **The teacher's outputs are used only as training targets, never as features**, and never
   for any observation in a validation or test fold.
2. **The teacher is refitted inside every training fold**, using only that fold's data, and its
   privileged look-ahead window must terminate before the fold's purge boundary.
3. **The student is evaluated with point-in-time features only.** It never sees a teacher
   output at inference.
4. **A hard-negative control is mandatory**: a student trained on censored labels with the
   censored observations simply dropped. If the distilled student does not beat *that*, the
   mechanism did nothing.

Full protocol in `DSE_DISTILLATION_VALIDATION_PROTOCOL.md` §5. This runs as **Phase 3, gated
on E2 passing** — not first.

---

## 10. Risks and failure modes

| Failure mode | Likelihood on DSE | Early-warning measurement | Mitigation |
|---|---|---|---|
| **All teachers learn the same signal** | **High — measured.** Three axes, not six (§5/RQ1) | Pairwise IC-series correlation; drop any teacher above 0.8 against another | Cap at three teachers, one per family |
| **The measured edge is just the low-volatility factor** | **High.** It is the only signal clearing *t* = 3 | Regress strategy returns on a low-vol decile portfolio; report residual alpha | Pre-declare this as the null and report the residual, not the raw result |
| **Model learns the floor artefact** | **High.** Zero-return-share IC triples in 2022–23 (§5/RQ3) | Era-stratified IC with the floor window broken out | Known-date administrative-state flag; report floor-era results separately; never pool |
| **Regime detector mislabels the floor as calm** | **Certain if an HMM is used** — documented by Sikder and predicted by §3.3 | Check the detector's state assignment for Nov 2022 – Dec 2023 | Do not build it |
| **Overfitting through experiment selection** | **High.** 12 proposed cells, 127 independent periods (§6) | Pre-registered trial count; DSR with honest trial count | 7 cells, hard gates, logged trials including abandoned ones |
| **Student copies teacher errors** | Moderate | Student-vs-teacher IC correlation; fidelity *and* generalization reported separately (Stanton et al. 2021) | Mandatory E5 direct-student control |
| **"Student beat teacher" is really regularisation** | **High** (Furlanello et al. 2018) | Direct student with matched regularisation and matched label smoothing | E5 with matched hyperparameter strength |
| **Privileged-teacher leakage** (§9) | **High if the protocol slips** | Shuffle test: permute teacher targets within fold; any surviving edge is leakage | The four-rule firewall, §9 |
| **Label censoring treated as noise** | **Certain if not addressed.** ~25% of the dependent variable (§3.6) | Share of training labels at a band edge or exactly zero | Censoring indicator as a feature; censored observations excluded from scoring; §9 as the research response |
| **Liquidity illusion** | Moderate | Re-run with ADV ≥ 1M and ≥ 10M; report both | ADV ≥ 5M primary; next-open execution; 5% participation cap (existing) |
| **Transaction-cost misestimation** | **High.** 0.40% fee is an unverified assumption (`KNOWN_LIMITATIONS.md`) | Report breakeven cost per strategy, as `README.md` already does for the risk-free rate | Reuse the existing fee/slippage scenario grid; report the full surface, not one point |
| **Excessive turnover** | **High** for a 5-session horizon | Turnover per rebalance; cost drag as a share of gross return | 20-session rebalance primary; turnover cap in the decision policy |
| **Survivorship bias** | **High on the delisting side** (§3.4) | Bound it with the 1999–2025 file's delisting evidence | Report the bound; do not claim removal. `README.md` open problem #3 is unresolved |
| **Insufficient sample size** | **Certain at h = 20** (§6) | Required-|IC| table, §6 | Select on h = 5; evaluate on h = 20; DSR throughout |
| **Adaptive instability** | n/a if §5/RQ6 is followed | — | Do not build it |
| **Stepping outside the repo's governance regime** | **High and easy to miss** (§3.1) | — | Decide explicitly whether the 482-name panel is governed or declared out of scope; write it down |

---

## 11. Final recommended research plan — the one to test first

**One experiment. Not ten options.**

> **Build a cost-aware, purged, cross-sectional 20-session ranking baseline on the 482-name
> adjusted DSE panel, and determine whether a single gradient-boosted ranker beats a linear
> model and a low-volatility rule by a margin that survives the Deflated Sharpe Ratio. Build no
> teachers until it does.**

| Element | Choice | Why |
|---|---|---|
| **Dataset** | `02_Adjusted_Data/Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv` | Zero duplicate keys, zero nulls, 3,173 sessions, 482 equities (§3.1) |
| **Universe** | 20d ADV ≥ 5,000,000 BDT; close ≥ 10 BDT; ≥ 250 prior sessions; not at a circuit band on the decision day; next session's bar exists | 128–258 names/session; next-day halt risk 0.03% (§3.5) |
| **Target** | **Cross-sectional rank of 20-session forward return** (primary); 5-session rank for model selection | Poh et al. (JFDS 2021); power at h = 5 is 4× (§6) |
| **Features** | ~15, three families only: trend (20/60/120d momentum, MA distance), risk (20/60d volatility, mean range, downside deviation), reversal/microstructure (5d return, zero-return share, Amihud, turnover rank) + a censoring indicator + a known-date administrative-state flag | §5/RQ1 says three axes. More features is more trials |
| **Models** | **E1a** zero-signal; **E1b** low-volatility rank rule; **E1c** reversed cross-sectional momentum; **E2a** ridge on ranked features; **E2b** LightGBM LambdaRank; **E4** shrunk rank-average ensemble of E1b/E2a/E2b | Five models, one target. The existing three rule engines supply E1 (§7) |
| **Initial teacher set** | **None.** Deferred until the E2 gate passes | §2.1: there is no baseline yet |
| **Validation** | Purged walk-forward, expanding window, 20-session purge + 20-session embargo; **final holdout 2024-02-01 → 2026-01-22 untouched** (and genuinely untouched — §5's diagnostics stopped at 2023-12-31); floor window Aug 2022 – Jan 2024 reported separately, never pooled; CPCV as a robustness check only | `DSE_DISTILLATION_VALIDATION_PROTOCOL.md` |
| **Metrics** | Primary: mean IC, ICIR, top-decile-minus-median spread. Economic: net-of-cost Sharpe at the existing fee/slippage grid, max drawdown, turnover, breakeven cost. Statistical: DSR with honest trial count, block bootstrap CIs, era-stratified stability | §6; brief §17 |
| **Costs** | Existing `BASELINE_FEE_PERCENT = 0.40`, `BASELINE_SLIPPAGE_PERCENT = 0.25`, 5% participation cap, next-open fills — unchanged | Comparability with the four existing strategies (§2.2) |
| **Compute** | A few CPU-hours total. `pip install lightgbm scipy scikit-learn` into `backend/.venv`. **No GPU, no Colab** | §2.1 |
| **Trial budget** | Declared before the first run: ≤ 24 configurations total across all of Phase 1, logged including abandoned ones | §6 |

**Gate.** If E2b does not beat E2a by **ΔIC ≥ 0.034** (*t* = 2) on walk-forward at h = 5, and
does not beat E1b at all, **stop.** Do not build teachers, do not build a student, do not build
a regime system. Write up the null: it is a real finding, it replicates Sikder (2026) on a
10× larger panel with a cross-sectional objective he did not test, and it is publishable.

**Why this is the most efficient first experiment.** It builds the one thing every later phase
needs and that currently does not exist — a leakage-safe cross-sectional feature, label,
validation and evaluation pipeline. It answers the question that actually gates everything
(*is there a learnable cross-sectional signal on DSE at all, net of costs?*) at the lowest cost.
It yields a thesis chapter whichever way it goes. And it refuses to spend the thesis's compute
budget on a six-teacher architecture whose central premise — complementary teacher knowledge —
has already been measured at three dimensions on this very data.

**And if you want the distillation contribution**, it is §9, as Phase 3, gated on this passing.
Not six teachers and a gating network. One privileged teacher, one censored label, and a market
that spent eighteen months with its prices nailed down.
