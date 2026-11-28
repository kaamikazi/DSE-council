# DSE AutoTrader

A research platform for the Dhaka Stock Exchange, and a negative result.

> **Paper trading only. Live broker execution is not implemented and is disabled in code.**
> **Nothing here is financial advice or a profitability claim.**

## The finding

Four rule-based strategies were backtested on a 10-name DSE blue-chip universe
(GP, ACI, BRACBANK, BATBC, SQURPHARMA, IDLC, LANKABAFIN, POWERGRID, RENATA, BERGERPBL)
over 2013-2026, with fees, slippage, integer lot sizes and next-open execution.

**All four underperformed equal-weight buy-and-hold. Buy-and-hold itself returned
6.77% annualized with a 42% maximum drawdown.**

| | annualized % | max drawdown % | Sharpe (rf=8%) | breakeven risk-free % |
|---|---|---|---|---|
| Quarterly rebalanced equal weight | 7.13 | -42.43 | -0.053 | 7.13 |
| Equal-weight buy & hold | 6.77 | -42.12 | -0.080 | 6.77 |
| Absolute momentum filter | 6.68 | -43.18 | -0.106 | 6.68 |
| Cross-sectional momentum | 4.38 | -67.58 | -0.195 | 4.38 |
| Defensive low-volatility | 3.84 | -47.93 | -0.260 | 3.84 |

`breakeven_risk_free_percent` is the risk-free rate at which each strategy's excess
return reaches zero. **Nothing in this study clears a ~7.1% hurdle** - and Bangladesh
364-day T-bill and bank FDR alternatives have spent much of this period above that.

This holds even with costs removed entirely. Zero-fee, zero-slippage reruns return
7.67%, 7.40% and 5.40% annualized respectively - still short of a realistic risk-free
rate. **Transaction-cost precision cannot rescue these strategies.**

### Read this before believing the table

- The **risk-free rate of 8% is an unverified placeholder** set in
  `historical_strategy_research.py`. Real Bangladesh Bank yields, ideally as a
  time-varying series, are needed to finish this properly. The breakeven column is
  the number that does not depend on that assumption.
- The universe is **survivor-selected**. All 15 symbols in the research datasets span
  an identical 2012-10-01 to 2026-01-22 window: no staggered listings, no delistings,
  no suspensions. A real universe does not look like that, and the bias flatters
  every row above, benchmark included.
- **The four strategies above are not walk-forward tested, and cannot be.** Their
  parameters are pre-declared, so there is nothing to refit; what the segments show
  is only that one fixed configuration behaved consistently across separate stretches
  of history. Segments are now purged by one rebalance interval so each scores
  decisions taken inside it, and the output no longer labels itself walk-forward or
  emits training-window keys for a step that trains nothing. The moving-average
  research surface, which does select parameters from a grid, runs a genuine purged
  walk-forward with a 75-session purge and an embargoed final holdout.
- **No Combinatorial Purged CV.** Walk-forward is the weaker out-of-sample scheme by
  the published comparisons, and no CPCV robustness check exists here yet.
- Parameter sensitivity is computed **in-sample**.

See [Known Limitations](docs/KNOWN_LIMITATIONS.md) for the full list.

## What is actually here

[Module status](docs/MODULE_STATUS.md) is generated from the import graph:
**15 live modules (13,115 lines)** reachable from the research entry points, and
**55 legacy modules (20,681 lines)** that are not. Build on the live set only.

- **Strategy research** - four deterministic portfolio engines with benchmark
  comparison, sub-period analysis, chronological holdouts and parameter sensitivity.
  Every run is content-hashed (code hash + parameter hash + dataset SHA-256).
- **Watchtower** - a local end-of-day scanner that reads manually saved DSE Day End
  pages and ranks all ~636 instruments for anomalies using robust statistics
  (median/MAD rather than mean/stdev). See [Watchtower](docs/WATCHTOWER.md).
- **Execution simulation** - DSE tick ladder, circuit bands, queue-ahead penalty,
  partial fills, settled-share checks. See [Execution model](docs/DSE_EXECUTION_MODEL.md).
- **Risk engine** - 18 pre-trade rejection codes and a fail-closed kill switch that
  starts in `reconciliation_required`. See [Risk engine](docs/RISK_ENGINE.md).

## Open problems (help wanted)

These are data problems, not code problems, and they block everything above:

1. **Corporate-action adjusted DSE price history.** Bonus shares and stock dividends
   are constant on DSE; an ex-bonus day reads as a ~50% crash to an unadjusted
   scanner. Watchtower currently flags all 636 instruments with
   `CORPORATE_ACTION_CHECK_REQUIRED` for exactly this reason.
2. **A corporate-action calendar** with coverage back to at least 2013.
3. **Point-in-time DSEX/DSE30 index membership** - needed to remove the survivorship
   bias above. No listing/delisting source currently exists in this repository, so
   the eligibility check is not implementable today.
4. **Verified broker fee schedules**, buy and sell sides separately.
5. **Bangladesh Bank risk-free yield series** for 2013-2026.

## Data sources used

Official: `dsebd.org` (Day End files, company and industry listings, DSEATS
documents), `sec.gov.bd` (Clearing & Settlement Rules, Depository User Regulation,
non-margin limit directive), `cdbl.com.bd` (Bye-Laws).

Historical: Mendeley Data `5mww8rb9td` and `23553sm4tn` (CC BY 4.0),
`amarstock.com`, `dsestocks.com`. Python adapters: `bdshare`, `bdfinance` - both
lack exchange execution timestamps, which is why they are gated to research use only.

Strategy research draws on
[paperswithbacktest/awesome-systematic-trading](https://github.com/paperswithbacktest/awesome-systematic-trading).

See [Data sources](docs/DATA_SOURCES.md) and [DSE data limitations](docs/DSE_DATA_LIMITATIONS.md).

## Setup

```powershell
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements\testing.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\alembic.exe upgrade head
```

Research commands and the Watchtower scanner:

```powershell
python -m app.minimal_v1_cli status
python -m app.watchtower_cli --refresh-instrument-master
```

Verification:

```powershell
$env:PYTHONPATH = "$(Get-Location);$(Split-Path (Get-Location))"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check app tests
.\.venv\Scripts\mypy.exe --strict --no-incremental app
```

See [Windows setup](docs/WINDOWS_SETUP.md), [Minimal V1](docs/MINIMAL_V1.md) and
[Testing](docs/TESTING.md).

## Safety invariants

```dotenv
TRADING_MODE=paper
LIVE_TRADING_ENABLED=false
BROKER_ADAPTER=disabled
```

`OfficialBrokerAdapter` raises on every method. Real-market qualification is `0/60`.
Never commit `.env`, broker credentials, account statements or portfolio records.

## License

**No license has been granted and no `LICENSE` file exists**, which means no one can
legally reuse, modify or redistribute this code. If you want contributions, this is
the first thing to fix.
