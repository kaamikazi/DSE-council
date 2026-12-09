# Pillar 1 Final Results — Phase 3 LUPI Distillation, Extensions & Final 2024–2026 Holdout

Completed 2026-12-06 inside `E:\DSE AutoTrader WorkCopy`.
Artifacts:
- `reports/research_distillation/phase3_lupi_report.json`
- `reports/research_distillation/phase4_extensions_report.json`
- `reports/research_distillation/final_holdout_report.json`
- `reports/research_distillation/trial_ledger.jsonl` (62 total entries; 46 selection trials; holdout evaluation #1 of 3 permitted)
- `docs/research/MODEL_INFO_SHEET.md` (Kapoor & Narayanan 2023 / L30)

---

## 1. Phase 3: Censored-Label Distillation under Privileged Information (LUPI)

Implemented per Lopez-Paz et al. (ICLR 2016 / D7) under the 4-rule privileged-teacher firewall (`phase3_lupi.py`, unit-tested in `test_pillar1_extensions.py`).

### Walk-Forward Results (`h = 20`, 7 expanding folds 2017–2023)

| Model | Full Dev IC (*t*) | Clean Pre-Floor IC (≤ 2021) | Teacher `T*` OOS Imputation IC | Censored Training Labels Repaired |
|---|---:|---:|---:|---:|
| `E6_ctrl_ridge` (drop censored) | +0.11656 (5.70) | +0.09044 | — | 0 |
| `E8_lupi_ridge` (LUPI distilled) | +0.11646 (5.69) | +0.09052 | **+0.7729** | 88,132 |
| `A18_shuffle_ridge` (leakage null) | +0.11684 (5.71) | +0.09065 | +0.7729 | 88,132 |
| `E6_ctrl_lgbm_rank` (drop censored) | +0.07913 (4.77) | +0.05136 | — | 0 |
| `E8_lupi_lgbm_rank` (LUPI distilled) | +0.07769 (4.70) | +0.05471 | **+0.7729** | 88,132 |
| `A18_shuffle_lgbm_rank` (leakage null) | +0.08165 (4.94) | +0.05495 | +0.7729 | 88,132 |

- **Gate 3 Verdict: FAILED (`ΔIC = −0.0001` vs. required `+0.034`).**
- **Interpretation:** The privileged teacher `T*` genuinely works as a latent-return estimator (`IC = +0.773` at `h=20`, `+0.543` at `h=5` on held-out uncensored rows), repairing 88,132 censored labels. Yet transferring those repaired labels produces zero out-of-sample gain over simply dropping censored rows (and matches the `A18` within-date shuffle null). **DSE's lack of post-cost net alpha is structural (illiquidity + costs), not an artifact of administrative price-floor or circuit-band censoring.**

---

## 2. Phase 4 Development Extensions (Proposal Bridge, Liquidity & SHAP)

### A. Random Forest Control (`E2c_random_forest`, Krauss et al. 2017 / L10) & Time-Varying Bangladesh Risk-Free Rate (`2017–2023`, WDI Deposit Rate Avg `6.18%–6.22%`)

| Model (`h = 20`) | Full Dev IC | Pre-Floor IC | Net 20/15 % | TV-Rf Sharpe (20/15) | Net 60/45 % | TV-Rf Sharpe (60/45) |
|---|---:|---:|---:|---:|---:|---:|
| `E1b_low_volatility` | +0.0968 | +0.0741 | −5.46% | −0.856 | +0.84% | −0.322 |
| `E2a_ridge` | +0.1166 | +0.0904 | −2.28% | −0.467 | −0.17% | −0.361 |
| `E2c_random_forest` | **+0.1235** | **+0.0966** | +0.12% | −0.267 | +1.67% | −0.123 |

Random Forest achieves the highest development IC (+0.0966 pre-floor, +0.0062 above Ridge — well below the +0.034 significance bar) and still fails to clear Bangladesh's contemporaneous deposit rate after costs.

### B. A20 Dual Liquidity-Proxy Sensitivity (Lesmond L16, Bekaert L17, Ahn et al. L18)

Fixed Ridge forecaster (`h = 20`), clean pre-floor IC across liquidity restrictions:
- `ADV ≥ 1M BDT` (loose): **+0.1041**
- `ADV ≥ 5M BDT` (primary): **+0.0904**
- `ADV ≥ 10M BDT` (strict): **+0.0877**
- `ADV ≥ 5M + Zero-Return Share ≤ 15%` (Bekaert proxy): **+0.0945**
- `ADV ≥ 5M + Amihud Bottom 75%` (Ahn proxy): **+0.1056**

Restricting to higher-ADV names monotonically attenuates IC (consistent with Avramov, Cheng & Metzker 2023 / L15).

### C. SHAP Feature Attribution (Lundberg & Lee 2017 / L33)

Both linear and tree SHAP independently rank **risk (`r_range_20`)** and **illiquidity (`r_turnover_20`)** as the top two drivers:
- **Ridge Linear SHAP (top 5):** `r_range_20` (0.0223, coef −0.0896), `r_turnover_20` (0.0204, coef −0.0794), `r_ret_5` (0.0110), `r_downside_dev_20` (0.0090), `r_mom_20` (0.0078).
- **LightGBM Tree SHAP (top 5):** `r_turnover_20` (0.2257), `r_range_20` (0.1102), `r_mom_60` (0.1090), `r_ret_5` (0.0888), `r_c_lock_share_20` (0.0799).

---

## 3. Single Pre-Registered Final Holdout (`2024-02-01 → 2025-12-23`)

**Holdout Evaluation #1 of 3 permitted** (`trial #62`, `n_dates = 449`, `n_rows = 69,445`, selection trial basis `N = 46`). Models were fitted **once** on development data (`≤ 2023-12-31`, purged + embargoed before `2024-02-01`) and scored against verified **Bangladesh Bank monthly 364-day T-bill yields** (mean **11.33%–11.38%** across the holdout).

> **Benchmark correction note (2026-12-07):** An earlier version of this table constructed the equal-weight universe proxy via `portfolio.simulate(..., top_k=146)` with `score=1.0`, which silently skipped 3 of 7 rebalance dates where fewer than 146 names were eligible while still annualizing over 420 sessions (reporting `−26.55%` / `−37.6%` max DD / `−5.888` TV Sharpe on a 4-point curve). The equal-weight reference below was recomputed in place via `simulate_equal_weight_universe` over **all eligible names per date** across all **7/7 rebalances** (`124–214` names, mean `158.6`, zero skipped periods) **without re-running the holdout or modifying `trial_ledger.jsonl`**. Also note that trial 62 was recorded from a dirty working tree (`code.dirty = "yes"`, `git_sha = f118a605`) with `dataset.sha256 = "not_computed"`, so the holdout run is not bit-reproducible from commit metadata alone.

| Model | Holdout IC (*t*, n_eff=22) | Daily IC > 0 (449 overlapping d) | Pre-Aug-2024 IC | Post-Aug-2024 IC | Top vs. Bottom Decile (20d) | Net 20/15 % (Gross) | Net 60/45 % (Max DD) | TV T-Bill Sharpe (60/45) | DSR (60/45, N=46) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| *EW Universe, All Eligible (0% cost, 7/7 reb.)* | — | — | — | — | — | *−18.75% (22/22 reb.)* | **−23.51%** (−34.6%) | −1.456 | — |
| `E1b_low_volatility` | +0.1562 (4.88) | 86.6% | +0.2045 | +0.1391 | +0.05% vs −4.35% | −11.40% (−2.43%) | **−8.91%** (**−15.9%**) | −1.296 | 0.000 |
| `E2a_ridge` | +0.1680 (5.85) | 89.5% | +0.1991 | +0.1571 | +0.08% vs −4.89% | −12.48% (−0.28%) | −14.99% (−21.6%) | −1.283 | 0.000 |
| `E8_lupi_ridge` | +0.1679 (5.86) | 89.5% | +0.1987 | +0.1571 | +0.08% vs −4.93% | −12.02% (+0.09%) | −15.72% (−23.5%) | −1.335 | 0.000 |
| `E2b_lgbm_rank` | +0.1406 (5.53) | 89.3% | +0.1663 | +0.1315 | −0.16% vs −4.48% | −13.60% (−2.31%) | −20.32% (−28.2%) | −1.190 | 0.000 |
| `E2c_random_forest` | **+0.1802** (**6.66**) | **93.3%** | **+0.2130** | **+0.1686** | −0.36% vs −5.62% | −16.52% (−5.08%) | −17.49% (−23.1%) | −1.243 | 0.000 |

*Note on `Daily IC > 0 (449 overlapping d)`: this is the share of 449 overlapping daily cross-sections of 20-day forward returns with positive rank IC. Because adjacent sessions share 19 of 20 forward return days, these daily observations are strongly autocorrelated and are **not** independent trials; statistical significance rests on the period-adjusted `t`-statistics computed on `n_independent_periods = 22`.*

### Headline Thesis Conclusion from the Untouched Holdout
1. **Forecast skill generalizes powerfully out-of-sample:** Every pre-declared model achieved statistically strong positive IC (`+0.141` to `+0.180`, period-adjusted *t* = 4.88–6.66 on `n_eff = 22` independent 20-session periods) across both the pre- and post-August 2024 political transition (Sarwar et al. 2026 / D2a), with top-vs-bottom 20-day spreads of **+4.3% to +5.3%** per period (exact range: `+4.32%` for `E2b_lgbm_rank` to `+5.26%` for `E2c_random_forest`).
2. **Moderate relative bear-market cushion, not a risk-adjusted breakthrough:** Against the corrected zero-cost equal-weight investable universe over the same 7 sixty-session rebalances (**−23.51% annualized, −34.6% max drawdown, TV T-bill Sharpe −1.456**), the five long-only strategies reduced 60/45 net drawdowns to **−15.9%** (`E1b_low_volatility`), **−21.6%** (`E2a_ridge`), **−23.1%** (`E2c_random_forest`), **−23.5%** (`E8_lupi_ridge`), and **−28.2%** (`E2b_lgbm_rank`), while lifting 60/45 time-varying Sharpe only modestly (from **−1.456** to **−1.190 to −1.335**). On the 20/15 policy, gross annualized returns stayed near flat only for the two linear models (`E2a_ridge` **−0.28%**, `E8_lupi_ridge` **+0.09%**), whereas the other models lost gross ground as well (`E2b_lgbm_rank` **−2.31%**, `E1b_low_volatility` **−2.43%**, `E2c_random_forest` **−5.08%**; compare equal-weight 20-session reference **−18.75%**).
3. **Long-only structural ceiling:** Because BSEC regulations prohibit retail short selling (`Short_Sale_Rules_2019.pdf`), top-decile stocks cannot harvest the `−4.35%` to `−5.62%` bottom-decile short leg. After 1.30% round-trip costs and against **11.3% Bangladesh Bank 364-day T-bill yields**, **every long-only ML strategy still fails economically (`Sharpe −1.19 to −1.34`, `DSR = 0.000`)**.
4. **LUPI null confirmed out-of-sample:** `E8_lupi_ridge` (`IC +0.16792`) matches `E2a_ridge` (`IC +0.16803`) to three decimal places on the holdout (`+0.168`), a difference of `0.00011`.
