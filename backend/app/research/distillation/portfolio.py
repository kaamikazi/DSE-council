"""Long-only top-k portfolio simulation with the repository's existing cost model.

Execution assumptions are taken unchanged from historical_strategy_research.py so that
results here sit alongside the four existing rule-based strategies on the same basis:
next-open fills, 0.40% fee and 0.25% slippage per side, 5% volume participation cap,
1,000,000 BDT starting capital, long-only, no leverage.

The forecast and the decision policy are measured separately. This module consumes a
score and nothing else; it never sees a feature or a label. That is what makes it
possible to say whether a change in net return came from the forecast or the policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C

SESSIONS_PER_YEAR = 240.0  # measured: 235-248 sessions per year in this panel


@dataclass(frozen=True)
class PortfolioResult:
    periods: pd.DataFrame
    metrics: dict[str, float | int | None]

    def as_dict(self) -> dict[str, object]:
        return {"metrics": self.metrics, "n_periods": len(self.periods)}


def _open_lookup(frame: pd.DataFrame) -> pd.Series:
    table = frame[["Ticker", "ord", "Open"]].dropna()
    return table.set_index(["Ticker", "ord"]).Open


def simulate(
    scored: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    top_k: int = C.TOP_K,
    rebalance: int = C.REBALANCE_SESSIONS,
    fee_percent: float = C.FEE_PERCENT,
    slippage_percent: float = C.SLIPPAGE_PERCENT,
    risk_free_annual_percent: float = 8.0,
    buffer_k: int | None = None,
) -> PortfolioResult:
    """Equal-weight top-k, rebalanced every `rebalance` sessions, open-to-open.

    `scored` must carry Date, Ticker, ord and `score`, restricted to eligible rows.
    `panel` supplies the Open prices used for fills.

    `buffer_k` adds hysteresis: a name already held is retained while it stays inside
    the top `buffer_k`, and is only sold once it drops out of that wider band. With
    `buffer_k = top_k` (the default) the portfolio is fully reconstituted at every
    rebalance, which is the Phase 1 behaviour and produced 79% turnover.

    Costs are charged per leg on the names that actually change:
        cost = side_cost * (n_buys + n_sells) / top_k
    With no buffer this reduces exactly to the Phase 1 formula, so Phase 1 numbers are
    unchanged by the introduction of this parameter.
    """
    opens = _open_lookup(panel)
    side_cost = (fee_percent + slippage_percent) / 100.0
    band = max(top_k, buffer_k or top_k)

    dates = pd.DatetimeIndex(sorted(scored.Date.unique()))
    if len(dates) < rebalance * 2:
        return PortfolioResult(pd.DataFrame(), {})

    rebalance_dates = list(dates[::rebalance])
    rows: list[dict[str, object]] = []
    held: set[str] = set()
    skipped_periods = 0

    for i, signal_date in enumerate(rebalance_dates[:-1]):
        block = scored[scored.Date == signal_date]
        if block.empty:
            skipped_periods += 1
            held = set()
            continue
        entry_ord = int(block["ord"].iloc[0]) + 1
        exit_ord = int(scored.loc[scored.Date == rebalance_dates[i + 1], "ord"].iloc[0]) + 1

        effective_k = min(top_k, len(block))
        shortfall = max(0, top_k - len(block))
        effective_band = min(band, len(block))
        ordered = block.nlargest(effective_band, "score").Ticker.tolist()
        # Retain held names still inside the wider band, in score order, then top up
        # from the best names not already held.
        retained = [t for t in ordered if t in held][:effective_k]
        candidates = [t for t in ordered if t not in held]
        picks = retained + candidates[: max(0, effective_k - len(retained))]

        name_returns = []
        filled: list[str] = []
        for ticker in picks:
            entry = opens.get((ticker, entry_ord))
            exit_price = opens.get((ticker, exit_ord))
            if entry is None or exit_price is None or not np.isfinite(entry) or entry <= 0:
                continue
            name_returns.append(float(exit_price) / float(entry) - 1.0)
            filled.append(ticker)
        if not name_returns:
            skipped_periods += 1
            held = set()
            continue

        gross = float(np.mean(name_returns))
        new = set(filled)
        n_buys = len(new - held)
        n_sells = len(held - new)
        # Denominator is the number of positions actually held, matching `gross`,
        # which is the equal-weight mean over filled names. Dividing by top_k instead
        # would charge cost against slots that hold nothing.
        cost = side_cost * (n_buys + n_sells) / max(1, len(new))
        rows.append(
            {
                "signal_date": signal_date,
                "entry_ord": entry_ord,
                "exit_ord": exit_ord,
                "n_filled": len(filled),
                "shortfall": shortfall,
                "gross_return": gross,
                "n_buys": n_buys,
                "n_sells": n_sells,
                "turnover": n_buys / max(1, len(new)),
                "cost": cost,
                "net_return": gross - cost,
            }
        )
        held = new

    if not rows:
        return PortfolioResult(pd.DataFrame(), {})

    periods = pd.DataFrame(rows)
    periods["equity_gross"] = (1.0 + periods.gross_return).cumprod()
    periods["equity_net"] = (1.0 + periods.net_return).cumprod()

    # Span is the exact sum of session lengths actually compounded into equity_net
    # (equals exit_ord[-1] - entry_ord[0] when contiguous, and never inflates across gaps).
    n_sessions = float((periods.exit_ord - periods.entry_ord).sum())
    years = max(1e-9, n_sessions / SESSIONS_PER_YEAR)
    final_net = float(periods.equity_net.iloc[-1])
    final_gross = float(periods.equity_gross.iloc[-1])

    periods_per_year = SESSIONS_PER_YEAR / rebalance
    net = periods.net_return
    ann_vol = float(net.std(ddof=1) * np.sqrt(periods_per_year)) if len(net) > 1 else np.nan
    ann_net = final_net ** (1.0 / years) - 1.0
    ann_gross = final_gross ** (1.0 / years) - 1.0
    rf = risk_free_annual_percent / 100.0

    drawdown = periods.equity_net / periods.equity_net.cummax() - 1.0
    downside = net[net < 0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else np.nan
    max_dd = float(drawdown.min())

    metrics = {
        "annualised_net_percent": round(100.0 * ann_net, 3),
        "annualised_gross_percent": round(100.0 * ann_gross, 3),
        "annualised_vol_percent": round(100.0 * ann_vol, 3) if np.isfinite(ann_vol) else None,
        "sharpe_excess": round((ann_net - rf) / ann_vol, 4) if ann_vol and np.isfinite(ann_vol) and ann_vol > 0 else None,
        "sortino_excess": round((ann_net - rf) / downside_vol, 4)
        if downside_vol and np.isfinite(downside_vol) and downside_vol > 0
        else None,
        "max_drawdown_percent": round(100.0 * max_dd, 3),
        "calmar": round(ann_net / abs(max_dd), 4) if max_dd < 0 else None,
        "breakeven_risk_free_percent": round(100.0 * ann_net, 3),
        "mean_turnover": round(float(periods.turnover.mean()), 4),
        "total_cost_drag_percent": round(100.0 * float(periods.cost.sum()), 3),
        "rebalances": int(len(periods)),
        "skipped_periods": int(skipped_periods),
        "short_periods": int((periods.shortfall > 0).sum()),
        "mean_names_held": round(float(periods.n_filled.mean()), 2),
        "risk_free_annual_percent_used": risk_free_annual_percent,
        "sessions_covered": int(n_sessions),
    }
    return PortfolioResult(periods, metrics)


def simulate_equal_weight_universe(
    universe: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    rebalance: int = C.REBALANCE_SESSIONS,
    fee_percent: float = 0.0,
    slippage_percent: float = 0.0,
    risk_free_annual_percent: float = 8.0,
) -> PortfolioResult:
    """True equal-weight benchmark across ALL eligible names on each rebalance date.

    Never applies a top_k cap or arbitrary tie-break: every distinct eligible ticker
    present on `signal_date` with valid next-open entry and exit prices is equally weighted.
    """
    opens = _open_lookup(panel)
    side_cost = (fee_percent + slippage_percent) / 100.0

    dates = pd.DatetimeIndex(sorted(universe.Date.unique()))
    if len(dates) < rebalance * 2:
        return PortfolioResult(pd.DataFrame(), {})

    rebalance_dates = list(dates[::rebalance])
    rows: list[dict[str, object]] = []
    held: set[str] = set()
    skipped_periods = 0

    for i, signal_date in enumerate(rebalance_dates[:-1]):
        block = universe[universe.Date == signal_date]
        if block.empty:
            skipped_periods += 1
            held = set()
            continue
        entry_ord = int(block["ord"].iloc[0]) + 1
        exit_ord = int(universe.loc[universe.Date == rebalance_dates[i + 1], "ord"].iloc[0]) + 1

        tickers = sorted(block.Ticker.unique().tolist())
        name_returns: list[float] = []
        filled: list[str] = []
        for ticker in tickers:
            entry = opens.get((ticker, entry_ord))
            exit_price = opens.get((ticker, exit_ord))
            if entry is None or exit_price is None or not np.isfinite(entry) or entry <= 0:
                continue
            name_returns.append(float(exit_price) / float(entry) - 1.0)
            filled.append(ticker)
        if not name_returns:
            skipped_periods += 1
            held = set()
            continue

        gross = float(np.mean(name_returns))
        new = set(filled)
        n_buys = len(new - held)
        n_sells = len(held - new)
        cost = side_cost * (n_buys + n_sells) / max(1, len(new))
        rows.append(
            {
                "signal_date": signal_date,
                "entry_ord": entry_ord,
                "exit_ord": exit_ord,
                "n_eligible": len(tickers),
                "n_filled": len(filled),
                "gross_return": gross,
                "n_buys": n_buys,
                "n_sells": n_sells,
                "turnover": n_buys / max(1, len(new)),
                "cost": cost,
                "net_return": gross - cost,
            }
        )
        held = new

    if not rows:
        return PortfolioResult(pd.DataFrame(), {})

    periods = pd.DataFrame(rows)
    periods["equity_gross"] = (1.0 + periods.gross_return).cumprod()
    periods["equity_net"] = (1.0 + periods.net_return).cumprod()

    n_sessions = float((periods.exit_ord - periods.entry_ord).sum())
    years = max(1e-9, n_sessions / SESSIONS_PER_YEAR)
    final_net = float(periods.equity_net.iloc[-1])
    final_gross = float(periods.equity_gross.iloc[-1])

    periods_per_year = SESSIONS_PER_YEAR / rebalance
    net = periods.net_return
    ann_vol = float(net.std(ddof=1) * np.sqrt(periods_per_year)) if len(net) > 1 else np.nan
    ann_net = final_net ** (1.0 / years) - 1.0
    ann_gross = final_gross ** (1.0 / years) - 1.0
    rf = risk_free_annual_percent / 100.0

    drawdown = periods.equity_net / periods.equity_net.cummax() - 1.0
    downside = net[net < 0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(periods_per_year)) if len(downside) > 1 else np.nan
    max_dd = float(drawdown.min())

    metrics = {
        "annualised_net_percent": round(100.0 * ann_net, 3),
        "annualised_gross_percent": round(100.0 * ann_gross, 3),
        "annualised_vol_percent": round(100.0 * ann_vol, 3) if np.isfinite(ann_vol) else None,
        "sharpe_excess": round((ann_net - rf) / ann_vol, 4) if ann_vol and np.isfinite(ann_vol) and ann_vol > 0 else None,
        "sortino_excess": round((ann_net - rf) / downside_vol, 4)
        if downside_vol and np.isfinite(downside_vol) and downside_vol > 0
        else None,
        "max_drawdown_percent": round(100.0 * max_dd, 3),
        "calmar": round(ann_net / abs(max_dd), 4) if max_dd < 0 else None,
        "breakeven_risk_free_percent": round(100.0 * ann_net, 3),
        "mean_turnover": round(float(periods.turnover.mean()), 4),
        "total_cost_drag_percent": round(100.0 * float(periods.cost.sum()), 3),
        "rebalances": int(len(periods)),
        "skipped_periods": int(skipped_periods),
        "min_names_held": int(periods.n_filled.min()),
        "max_names_held": int(periods.n_filled.max()),
        "mean_names_held": round(float(periods.n_filled.mean()), 2),
        "risk_free_annual_percent_used": risk_free_annual_percent,
        "sessions_covered": int(n_sessions),
    }
    return PortfolioResult(periods, metrics)


def cost_surface(scored: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Net annualised return across the existing fee and slippage scenario grid.

    Reported in full rather than at one point, because the 0.40% fee remains an
    unverified assumption (see KNOWN_LIMITATIONS.md).
    """
    rows = []
    for fee_label, fee in C.FEE_SCENARIOS.items():
        for slip_label, slip in C.SLIPPAGE_SCENARIOS.items():
            result = simulate(scored, panel, fee_percent=fee, slippage_percent=slip)
            if not result.metrics:
                continue
            rows.append(
                {
                    "fee_scenario": fee_label,
                    "fee_percent": fee,
                    "slippage_scenario": slip_label,
                    "slippage_percent": slip,
                    "annualised_net_percent": result.metrics["annualised_net_percent"],
                    "max_drawdown_percent": result.metrics["max_drawdown_percent"],
                }
            )
    return pd.DataFrame(rows)
