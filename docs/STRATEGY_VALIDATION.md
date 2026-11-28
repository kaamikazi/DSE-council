# Strategy Validation

Milestone 2 reports Sharpe, Sortino, Calmar, maximum drawdown, drawdown duration, expectancy, profit factor, turnover and benchmark alpha. Walk-forward splits and parameter sensitivity generate per-symbol HTML/JSON evidence for GP, SQURPHARMA, BRACBANK, BATBC, ACI, RENATA, CITYBANK and BEXIMCO when usable data exists; missing data is reported rather than inferred. These reports are not profitability claims.

Initial research instruments are GP, SQURPHARMA, BRACBANK, BATBC, ACI, RENATA, CITYBANK and BEXIMCO. They are test instruments, not recommendations.

## Extended Performance Metrics
Every backtest computes the following metrics to assess viability:
- **Profit Factor**: Ratio of gross profits to gross losses (gross profits / gross losses).
- **Expectancy**: Expected P&L per trade (win rate * average win - loss rate * average loss).
- **Turnover Rate**: Traded volume divided by starting capital.
- **Benchmark Alpha**: Excess annualized return of the strategy compared to DSEX index returns.
- **Drawdown Duration**: Longest consecutive number of bars the portfolio equity stays below its historical peak.

## Walk-Forward & Parameter Sensitivity
Two different surfaces exist and must not be conflated in a write-up.

- **Purged walk-forward selection** (moving-average research surface, `PARAMETER_GRID`):
  genuinely selects a grid pair on each training block, then scores that pair on a
  validation window separated from the block by `PURGE_SESSIONS` (75 sessions, the
  longest lookback in the grid). Without that gap the winning pair would be scored on
  sessions that helped choose it. The final holdout is embargoed by the same gap and is
  never retuned. A series too short to support the purge raises rather than reporting a
  contaminated result as out-of-sample.
- **Purged chronological segmentation** (the four pre-declared portfolio strategies):
  **not** walk-forward optimization, and must never be described as such. No parameter
  is searched or refitted, so there is no training step to purge against in the
  Lopez de Prado sense. Each segment after the first drops its opening three months —
  one full rebalance interval — so it scores allocations chosen inside the segment
  rather than the previous segment's last decision. The claim this supports is the
  weaker one: the single declared configuration did not depend on one favourable
  period.
- **Not implemented**: Combinatorial Purged CV. Walk-forward is the weaker scheme by
  the published comparisons, so a CPCV robustness check remains outstanding.
- **Parameter Sensitivity Matrix**: Evaluates strategy performance (MA Crossover fast/slow parameters: 10/30, 20/50, 30/100) and outputs returns, Sharpe ratios, and max drawdowns for comparison.

## Report Generation
Backtests generate structured outputs:
- **JSON**: Detailed metrics, transaction histories, and equity curves.
- **HTML**: Self-contained, styled operator reports featuring metric tables.
- All backtests enforce next-bar execution rules to prevent same-bar look-ahead bias.
- Results are fixture-based research instruments; do not claim profitability.
