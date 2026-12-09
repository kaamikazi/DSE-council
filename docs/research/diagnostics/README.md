# Diagnostic scripts

Read-only scripts that produced every number in `../DSE_DISTILLATION_RESEARCH.md` §3, §5 and
§6. They write nothing and modify nothing. Run them to reproduce or challenge the audit.

```powershell
Set-Location "E:\DSE AutoTrader\backend"
.\.venv\Scripts\python.exe -I ..\docs\research\diagnostics\01_profile_1999_2025.py
```

Requires `pandas` 2.3.3 and `numpy` 2.5.1, both already in `backend\.venv`. **`scipy` is not
installed**, which is why `06_diag_ic_complementarity.py` computes Spearman correlations from
explicit rank transforms rather than `pandas.corr(method="spearman")`.

| Script | Produces | Research doc section |
|---|---|---|
| `01_profile_1999_2025.py` | Row/symbol counts, date range, duplicate keys and per-symbol spans for the 1999–2025 adjustment-unknown file | §3.1 |
| `02_profile_lifecycle_dupes.py` | Listing/delisting year distributions, per-year coverage, duplicate-key structure and conflicting-close counts | §3.1, §3.4 |
| `03_profile_adjusted_liquidity.py` | Adjusted vs unadjusted divergence, zero-return and zero-volume shares, return quantiles, circuit-band mass, per-ticker turnover, cross-sectional breadth | §3.2, §3.5, §3.6 |
| `04_profile_survivorship_regimes.py` | Ticker lifecycles, internal suspension gaps, calendar gaps (the 2020 closure), DSEX annual return and volatility | §3.3, §3.4 |
| `05_profile_floor_regime.py` | Annual and monthly zero-return share through the floor period; investable-universe breadth by year at two ADV thresholds | §3.3, §3.5 |
| `06_diag_ic_complementarity.py` | Daily cross-sectional IC for nine signals at h=5 and h=20; IC time-series correlation matrix; pooled rank correlations; IC by year | §5 RQ1, RQ3 |
| `07_diag_power_bands_disagreement.py` | Next-session executability, independent-period counts and required effect sizes, signal-disagreement diagnostics. **Its return-cluster counts near round percentages are superseded by `08`/`09`** — see the correction note below | §3.6, §5 RQ4, §6 |
| `08_measure_circuit_bands.py` | The daily price limit as a step function of prior close (10% / 8.75% / 7.50% / 6.25%), year-by-year limit stability, zero-return and locked-day shares, floor-period asymmetry | §3.6 |
| `09_tick_size_vs_band.py` | Tick-size test: shows the return cluster near ±2.00% is the 0.10 BDT price grid, not a circuit tier | §3.6 correction |
| `14_survivorship_bound.py` | Falsifies the 1999–2025 file as delisting evidence (80% of apparent delistings fall in December; 4 of 5 testable names keep trading for 549–1,001 sessions afterwards), then bounds the exposure that *is* measurable from the adjusted panel's own exits | §9 item 4 |

**Correction, 2026-11-29.** Script `07` reported that 7.6% of liquid stock-days close within
0.2pp of ±2.00% and an earlier draft of the research report read that as a circuit tier. `09`
shows it is not: those rows span prior closes from 4.57 to 8,389 BDT and their price changes
are ordinary integer multiples of the 0.10 BDT tick, so the cluster is the density of a
discrete price grid inside a narrow sampling window. `08` recovers the real tiered table from
the 99.5th percentile of |return| by price bucket. The research report §3.6 carries the
correction; `07` is left unedited so the original measurement stays auditable.

**Holdout discipline.** `06` and `07` both begin with

```python
A = A[A.Date <= "2023-12-31"]
```

so no observation on or after 2024-01-01 entered any diagnostic. The proposed final holdout
(2024-02-01 → 2026-01-22) is untouched, and that claim is checkable by reading those two
lines. Keep it that way: if you extend these scripts, do not remove that filter.

Scripts `01`–`05` are pure data-quality profiling and do read the full file range, which is
appropriate — knowing how many rows and duplicate keys a file has is not a modelling decision.
