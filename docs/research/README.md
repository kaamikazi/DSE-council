# Cross-sectional ML research stream

Research only. Nothing here participates in paper trading, order submission or risk control.
Code lives in `backend/app/research/distillation/`, tests in
`backend/tests/test_research_distillation.py`, artefacts in
`reports/research_distillation/`.

> ## PROGRAMME CLOSED — 2026-11-29
>
> Stopped deliberately at the pre-declared Gate 1 failure, not abandoned mid-run. Phases 1,
> 1b and 1c were completed; **Phase 2 (teachers and distillation) and Phase 3 (censored-label
> distillation) were never built**, and that was the correct decision under the gate rather
> than a shortfall. The reasons are recorded in `DSE_DISTILLATION_PHASE1_RESULTS.md` §12 and
> in `DSE_DISTILLATION_EXPERIMENT_MATRIX.md` §8.
>
> **The finding in one sentence:** a linear model on the DSE cross-section produces a real
> out-of-sample forecast (mean IC **+0.0906** in the clean pre-floor era, leakage-verified),
> but after controlling for the low-volatility and illiquidity premia **essentially none of it
> remains** (+0.0139, *t* = 0.76), and because the edge is substantially an illiquidity premium
> transaction costs eliminate it — 11.96% gross becomes 1.27% net, and the best of six
> pre-declared lower-turnover policies reaches only 5.27%, below equal-weight buy-and-hold's
> 6.77%.
>
> **Before writing any of this up**, discharge the short list in
> `DSE_DISTILLATION_PHASE1_RESULTS.md` §9. Two of the four are done as of 2026-12-05 — the
> CPCV/PBO robustness check and the dead market-state features, in
> `DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md`. Neither changed the conclusion, as expected.
> **All four are now discharged** (2026-12-06), and two of them changed what can be
> claimed. The paired ridge-versus-rule test: in the clean pre-floor era ridge's advantage
> over the low-volatility rule has a bootstrap interval spanning zero (+0.0163,
> [-0.005, 0.036], p = 0.0725), so it is **not** established there. The survivorship bound:
> item 4's premise was false — the 1999-2025 file records assembly truncation, not
> delistings — so the bound comes from the adjusted panel's own exits instead, at **0.93%**
> of eligible name-sessions, with vendor-level selection left explicitly unquantified. Phase 1d
> also corrected the feature count (17 declared, 14 effective — not 16 and 13) and pinned
> the trial basis the published DSR rests on.

## State at close — 2026-11-29

**Gate 1 failed at both horizons. Phase 2 is not built.** A ridge regression on 14 ranked
features reaches mean cross-sectional IC **+0.1167** at a 20-session horizon (*t* = 5.70,
77.2% of days positive), beats LightGBM LambdaRank by 0.038, and converts to **+11.96% gross
but +1.17% net** of the repository's existing cost assumptions. Deflated Sharpe 0.000.

The edge is verified against a label-permutation test on the real panel: shuffling labels
within date drives ridge IC from +0.1167 to −0.0036. It is a genuine forecast, destroyed by
79% turnover against a 1.30% round-trip cost.

**Phase 1b (turnover) is run and closed.** Six pre-declared policy cells with the forecaster
held fixed: 60-session rebalancing with a 3× hysteresis band quadruples net return to **5.27%**
and cuts cost drag from 67.5% to 19.2%, but gross falls to 8.27% as the signal decays over the
longer hold, Sharpe stays negative at −0.114, and the result is still below equal-weight
buy-and-hold's 6.77%. Turnover was the binding constraint; fixing it is not enough.

**Phase 1c (attribution) is run and closed, and it is the key result.** Orthogonalising the
ridge score within each date against the risk family leaves **65.3% of the IC** (+0.0763,
*t* = 4.94) — so the edge is *not* merely the low-volatility effect. Add the liquidity family
and only **24.5% remains** (+0.0286, *t* = 1.75), failing even a *t* = 2 bar.

Re-run on the **pre-floor era only** (≤ 2021, which excludes the price-control period and so
rules out the censoring indicator masquerading as liquidity), the result is sharper, not weaker:
raw IC is **+0.0906** and the risk-plus-liquidity residual is **+0.0139 at *t* = 0.76** with a
bootstrap interval spanning zero — only 15.3% retained. **In the clean era, essentially all of
the forecast is exposure to the low-volatility and illiquidity premia**, which is why costs
destroy it: the names carrying the edge are the expensive ones to trade. This instantiates
Avramov, Cheng & Metzker (2023) on a frontier market.

**Use +0.0906, not +0.1167**, in anything written up: the full-sample figure is inflated by
18 months of administrative price control.

The holdout, 2024-02-01 → 2026-01-22, is untouched (`holdout_evaluations: 0`).

## Documents

| Document | What it is |
|---|---|
| [DSE_DISTILLATION_PHASE1_RESULTS.md](DSE_DISTILLATION_PHASE1_RESULTS.md) | **Start here.** What was run, what it found, the two defects found and fixed, and what is owed |
| [DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md](DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md) | CPCV and PBO, the feature-count correction, and the trial basis the published DSR rests on |
| [DSE_DISTILLATION_RESEARCH.md](DSE_DISTILLATION_RESEARCH.md) | The pre-build audit: repository inspection, data audit, the six research questions answered on the data, architecture comparison, failure modes |
| [DSE_DISTILLATION_ARCHITECTURE.md](DSE_DISTILLATION_ARCHITECTURE.md) | Architecture, mathematical formulation, module contracts, configuration, tests, compute budget |
| [DSE_DISTILLATION_EXPERIMENT_MATRIX.md](DSE_DISTILLATION_EXPERIMENT_MATRIX.md) | The 7-cell matrix, three gates, phased roadmap, 20 ablations |
| [DSE_DISTILLATION_VALIDATION_PROTOCOL.md](DSE_DISTILLATION_VALIDATION_PROTOCOL.md) | 18-channel leakage audit, split design, out-of-fold teacher scheme, multiple-testing control, pre-registration checklist |
| [DSE_DISTILLATION_PAPER_LIST.md](DSE_DISTILLATION_PAPER_LIST.md) | Verified literature, what the field does *not* contain, and corrections to the assignment brief |
| [BANGLADESH_RISK_FREE_RATE.md](BANGLADESH_RISK_FREE_RATE.md) | What could and could not be sourced for the risk-free rate that every Sharpe in this repository depends on. Data in `data/reference/bangladesh_risk_free_rates.csv`, with per-observation provenance |
| [diagnostics/](diagnostics/) | Ten read-only scripts reproducing every number in the audit |

## Reproducing

```powershell
Set-Location "E:\DSE AutoTrader\backend"
.\.venv\Scripts\python.exe -m pip install -r requirements\research.in
$env:PYTHONPATH = "$(Get-Location);$(Split-Path (Get-Location))"
.\.venv\Scripts\python.exe -c "from app.research.distillation import runner; runner.run_phase1()"
```

Verification, all three clean as of 2026-11-29:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_research_distillation.py
```

20 tests pass; `mypy --strict --no-incremental app` reports no issues across 141 source files;
`ruff check app\research tests\test_research_distillation.py` passes.

## Things to know before extending this

- **The ledger stands at 44 entries; the DSR basis is 36.** Phase 1's budget was 24 and is
  spent; Phase 1b's six policy cells were run twice (once under a superseded cost denominator),
  taking the total to 36, Phase 1c's attribution regressions another 6, and Phase 1d's two
  robustness runs another 2, for 44. Every fit increments
  `reports/research_distillation/trial_ledger.jsonl`.

  **Use `registry.selection_trial_count()`, not `trial_count()`, for the Deflated Sharpe
  Ratio.** It returns **36** — the 24 walk-forward fits plus the 12 policy cells — which is
  exactly the `n_trials` the published **0.0063** was computed with. Attribution regressions
  explain a fixed model and robustness refits re-estimate a declared one; neither creates an
  opportunity to select a flattering configuration, so counting them would mean checking your
  work harder reported a worse DSR. See
  `DSE_DISTILLATION_PHASE1D_ROBUSTNESS.md` §7. Any further work must declare its own budget
  and carry the cumulative *selection* count.
- **`HOLDOUT_START` is a module constant and `splits.walk_forward` raises on any fold that
  reaches it.** Three holdout evaluations are permitted across the whole programme; zero have
  been used.
- ~~**Three of the 16 declared features are dead.**~~ **Fixed 2026-12-05.** The count was 17
  declared, 14 effective; the three market-state columns are now removed. Original note: the
  market-state columns are constant within
  a date, so their cross-sectional rank is constant and their ridge coefficients are exactly
  zero. Effective dimensionality is 13. Fix or remove them before trusting any power
  calculation that assumes 16.
- **The research panel is the adjusted 2012–2026 file, not the 1999–2025 one**, which carries
  68,739 duplicate `(symbol, date)` keys and unknown adjustment status. `dataset.load_panel()`
  refuses a file with duplicate keys.
- **The 482-name panel is outside this repository's provenance regime**, which currently covers
  only the 15-symbol governed JSONL subsets. That was a deliberate choice and it is recorded in
  `DSE_DISTILLATION_RESEARCH.md` §3.1 — decide explicitly before publishing from it.
