"""Forecast and economic metrics, with honest degrees of freedom throughout.

The one rule that matters here: a t-statistic on an overlapping-label panel uses
n_dates / h effective observations, NOT the number of stock-days. On this panel at
h = 20 that is the difference between 127 and about 400,000 - a factor of ~57 in the
reported t. Every function that produces a t or a confidence interval takes the
horizon and divides.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < C.MIN_NAMES_PER_DATE:
        return np.nan
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def daily_ic(frame: pd.DataFrame, score: str, target: str) -> pd.Series:
    """Per-date cross-sectional Spearman IC."""
    out = {}
    for date, group in frame.groupby("Date", sort=True):
        out[date] = _spearman(group[score].to_numpy(), group[target].to_numpy())
    return pd.Series(out).dropna()


def ic_summary(ic: pd.Series, horizon: int) -> dict[str, Any]:
    n_eff = max(1.0, len(ic) / horizon)
    mean = float(ic.mean())
    sd = float(ic.std(ddof=1)) if len(ic) > 1 else np.nan
    return {
        "mean_ic": round(mean, 5),
        "sd_ic": round(sd, 5) if np.isfinite(sd) else None,
        "icir": round(mean / sd, 4) if sd and np.isfinite(sd) and sd > 0 else None,
        "t_stat": round(mean / (sd / np.sqrt(n_eff)), 3) if sd and sd > 0 else None,
        "n_dates": int(len(ic)),
        "n_independent_periods": int(n_eff),
        "hit_rate": round(float((ic > 0).mean()), 4),
    }


def decile_spread(frame: pd.DataFrame, score: str, target: str, deciles: int = 10) -> dict[str, float]:
    """Mean forward return of the top decile minus the cross-sectional median.

    Reported against the median rather than the bottom decile because the strategy is
    long-only: the bottom decile is not investable here (no short selling in the
    existing execution model).
    """
    rows = []
    for _date, group in frame.groupby("Date", sort=True):
        if len(group) < deciles * 3:
            continue
        rank = group[score].rank(pct=True)
        top = group.loc[rank > 1.0 - 1.0 / deciles, target].mean()
        median = group[target].median()
        bottom = group.loc[rank <= 1.0 / deciles, target].mean()
        rows.append({"top": top, "median": median, "bottom": bottom})
    if not rows:
        return {}
    table = pd.DataFrame(rows)
    return {
        "top_decile_mean_fwd": round(float(table.top.mean()), 5),
        "median_mean_fwd": round(float(table["median"].mean()), 5),
        "bottom_decile_mean_fwd": round(float(table.bottom.mean()), 5),
        "top_minus_median": round(float((table.top - table["median"]).mean()), 5),
        "top_minus_bottom": round(float((table.top - table.bottom).mean()), 5),
    }


def block_bootstrap_ci(
    ic: pd.Series, horizon: int, *, draws: int = 2000, alpha: float = 0.05, seed: int = C.SEED
) -> dict[str, float]:
    """Stationary block bootstrap CI for mean IC. Block length 2h.

    An i.i.d. bootstrap is invalid on overlapping labels; blocks of 2h preserve the
    dependence the overlap creates.
    """
    values = ic.to_numpy()
    if len(values) < 4 * horizon:
        return {}
    rng = np.random.default_rng(seed)
    block = max(2, 2 * horizon)
    n_blocks = int(np.ceil(len(values) / block))
    means = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, len(values), size=n_blocks)
        sample = np.concatenate([np.take(values, np.arange(s, s + block), mode="wrap") for s in starts])
        means[i] = sample[: len(values)].mean()
    return {
        "boot_mean": round(float(means.mean()), 5),
        "boot_lo": round(float(np.quantile(means, alpha / 2)), 5),
        "boot_hi": round(float(np.quantile(means, 1 - alpha / 2)), 5),
        "boot_p_le_zero": round(float((means <= 0).mean()), 4),
    }


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt

    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    from statistics import NormalDist

    return float(NormalDist().inv_cdf(p))


def deflated_sharpe(
    observed_sharpe: float,
    *,
    n_trials: int,
    n_periods: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    variance_of_trial_sharpes: float | None = None,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    `n_trials` must be the honest count of every configuration fitted, including
    abandoned ones. Understating it is the most common way this statistic is rendered
    meaningless, and it is nearly always accidental.
    """
    if n_trials < 1 or n_periods < 4:
        return {}
    var_trials = variance_of_trial_sharpes if variance_of_trial_sharpes is not None else 1.0 / n_periods
    sd_trials = float(np.sqrt(max(var_trials, 1e-12)))

    euler = 0.5772156649015329
    e = float(np.e)
    expected_max = sd_trials * (
        (1 - euler) * _norm_ppf(1 - 1.0 / n_trials) + euler * _norm_ppf(1 - 1.0 / (n_trials * e))
    )

    denom = np.sqrt(
        max(1e-12, 1.0 - skew * expected_max + ((kurtosis - 1.0) / 4.0) * expected_max**2)
    )
    z = (observed_sharpe - expected_max) * np.sqrt(max(1, n_periods - 1)) / denom
    return {
        "observed_sharpe": round(float(observed_sharpe), 4),
        "expected_max_sharpe_under_null": round(float(expected_max), 4),
        "dsr": round(float(_norm_cdf(z)), 4),
        "n_trials": int(n_trials),
        "n_periods": int(n_periods),
    }


def stratify(frame: pd.DataFrame, score: str, target: str, horizon: int, by: str) -> pd.DataFrame:
    """Mean IC within each stratum. `E_floor` is always reported separately."""
    rows = []
    for key, group in frame.groupby(by, sort=True):
        ic = daily_ic(group, score, target)
        if ic.empty:
            continue
        summary = ic_summary(ic, horizon)
        summary[by] = key
        rows.append(summary)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index(by).sort_index()


def paired_ic_test(
    ic_a: pd.Series, ic_b: pd.Series, horizon: int, *, label_a: str = "a", label_b: str = "b"
) -> dict[str, Any]:
    """Paired per-date comparison of two models' cross-sectional IC.

    Protocol section 9 item 2: marginal bootstrap intervals on two IC means can overlap
    while the models still differ reliably, because the two series share dates and are
    strongly correlated through the common market. Differencing within date removes that
    shared component, which is why the paired test is the right one and the marginal
    comparison is not.

    Both the paired t and a block bootstrap on the difference are reported; the bootstrap
    is the one to quote, since overlapping labels make the t's independence assumption
    false, and the block length that fixes it is already 2h here.
    """
    joined = pd.concat([ic_a.rename("a"), ic_b.rename("b")], axis=1, join="inner").dropna()
    if len(joined) < 4 * horizon:
        return {"n_dates": int(len(joined)), "insufficient": True}
    diff = joined.a - joined.b
    n = int(len(diff))
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    t_stat = mean / (sd / np.sqrt(n)) if sd > 0 else 0.0
    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_dates": n,
        f"mean_ic_{label_a}": round(float(joined.a.mean()), 6),
        f"mean_ic_{label_b}": round(float(joined.b.mean()), 6),
        "mean_difference": round(mean, 6),
        "sd_difference": round(sd, 6),
        "paired_t": round(float(t_stat), 4),
        "share_of_dates_a_higher": round(float((diff > 0).mean()), 4),
        "ic_correlation": round(float(joined.a.corr(joined.b)), 4),
        "block_bootstrap": block_bootstrap_ci(diff, horizon),
    }
