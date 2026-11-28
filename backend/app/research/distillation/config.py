"""Frozen configuration for the cross-sectional research stream.

Every constant here is pre-declared before the first fit, per
`docs/research/DSE_DISTILLATION_VALIDATION_PROTOCOL.md` section 8. Changing one is a
new trial and must be logged in the registry.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

# --- Data -------------------------------------------------------------------------
# The adjusted panel. Chosen over the 1999-2025 file, which carries 68,739 duplicate
# (symbol, date) keys and unknown adjustment status.
PANEL_CSV = (
    REPO_ROOT
    / "Thesis Dataset - Private Faculty Review"
    / "02_Adjusted_Data"
    / "Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv"
)
UNADJUSTED_CSV = (
    REPO_ROOT
    / "Thesis Dataset - Private Faculty Review"
    / "03_Unadjusted_Data"
    / "Mendeley_DSE_Historical_Prices_Unadjusted_2012_to_2026.csv"
)
CACHE_DIR = REPO_ROOT / "data" / "research_cache"
RESULTS_DIR = REPO_ROOT / "reports" / "research_distillation"

EXPECTED_PANEL_ROWS = 1_080_313
EXPECTED_PANEL_TICKERS = 486
EXPECTED_PANEL_SESSIONS = 3_173

INDEX_PREFIX = "00"  # 00DSEX, 00DS30, ... are index codes, not equities
MARKET_INDEX = "00DSEX"

# --- Calendar ---------------------------------------------------------------------
# The COVID closure, expressed as the span during which the market was SHUT. The last
# session before it was 2020-03-25 and the first session after it was 2020-05-31, so
# the closed span is the 66 days between them.
#
# An earlier draft wrote this as ("2020-03-25", "2020-05-31"), i.e. the two sessions
# that bracket the gap rather than the gap itself. That made
# dataset.closure_boundary_ords() return 2020-03-24, one session early, so a label
# starting exactly on 2020-03-25 was treated as valid although its forward window
# spanned the shutdown. Caught by test_closure_boundary_detected_in_real_panel.
CLOSURE_SPANS: tuple[tuple[str, str], ...] = (("2020-03-26", "2020-05-30"),)

# --- Known-date administrative state (never estimated; see research doc 3.3) -------
# Floor prices were imposed market-wide in late July 2022 and removed in stages from
# late 2023 into early 2024. These boundaries are the dated regulatory episode, not a
# fitted regime. The measured zero-return share corroborates them: 10.2% in 2022-07,
# 65.6% by 2022-12, 50.6% in 2023-12, 31.7% in 2024-01, 11.2% in 2024-02.
ADMIN_FLOOR_START = "2022-07-28"
ADMIN_FLOOR_UNWIND_START = "2023-12-01"
ADMIN_FLOOR_END = "2024-01-31"

ERA_BOUNDARIES: tuple[tuple[str, str, str], ...] = (
    ("E_pre", "2012-10-01", "2020-03-24"),
    ("E_closure", "2020-03-25", "2020-05-31"),
    ("E_recover", "2020-06-01", "2022-07-27"),
    ("E_floor", "2022-07-28", "2023-11-30"),
    ("E_unwind", "2023-12-01", "2024-01-31"),
    ("E_post", "2024-02-01", "2026-01-22"),
)

# --- Splits -----------------------------------------------------------------------
# IMMUTABLE. The first post-floor normal-market session month. Any fold overlapping
# this raises. Three holdout evaluations are permitted across the whole programme.
HOLDOUT_START = "2024-02-01"
DEVELOPMENT_END = "2023-12-31"

PURGE_SESSIONS = 20  # = label horizon h for the primary target
EMBARGO_SESSIONS = 20
MIN_TRAIN_SESSIONS = 750

# --- Universe ---------------------------------------------------------------------
ADV20_MIN_BDT = 5_000_000.0
MIN_CLOSE_BDT = 10.0
MIN_HISTORY_SESSIONS = 250
MIN_NAMES_PER_DATE = 30  # dates thinner than this are not scored

# --- Labels -----------------------------------------------------------------------
HORIZON_SELECTION = 5  # 533 independent periods -> model selection
HORIZON_EVALUATION = 20  # 127 independent periods -> economic evaluation
RANK_GRADES = 10  # relevance buckets for the pairwise ranking objective

# --- Circuit bands --------------------------------------------------------------
# Measured, not assumed. The 99.5th percentile of |daily return| by prior-close
# bucket over 2012-10..2023-12 recovers DSE's published tier table almost exactly:
#   <200 BDT -> 9.94-9.97 | 200-500 -> 8.74 | 500-1000 -> 7.50 | 1000-2000 -> 6.30
# Reproduce with docs/research/diagnostics/08_measure_circuit_bands.py.
#
# NOTE: an earlier draft of the research report read a cluster of returns near
# +/-2.00% as a circuit tier. It is not. Those rows span prior closes from 4.57 to
# 8,389 BDT and their price changes are ordinary integer multiples of the 0.10 BDT
# tick, so the cluster is the density of a discrete price grid inside a 0.3pp window,
# not a limit. Corrected in the research report section 3.6.
BAND_TIERS: tuple[tuple[float, float], ...] = (
    (200.0, 0.1000),
    (500.0, 0.0875),
    (1000.0, 0.0750),
    (2000.0, 0.0625),
    (float("inf"), 0.1000),  # >2000 BDT: only 3,340 observations, tier not resolvable
)
BAND_TOLERANCE = 0.002  # 0.2pp of the tier limit counts as pinned

# --- Costs (unchanged from historical_strategy_research.py, for comparability) -----
FEE_PERCENT = 0.40
SLIPPAGE_PERCENT = 0.25
MAX_VOLUME_PARTICIPATION = 0.05
STARTING_CAPITAL_BDT = 1_000_000.0
ROUND_TRIP_COST = 2.0 * (FEE_PERCENT + SLIPPAGE_PERCENT) / 100.0  # 0.0130

FEE_SCENARIOS = {"low_cost_research": 0.10, "current_conservative_draft": 0.40, "stricter_cost_stress": 0.75}
SLIPPAGE_SCENARIOS = {"optimistic": 0.00, "balanced": 0.10, "pessimistic": 0.25, "severe_stress": 0.50}

# --- Decision policy --------------------------------------------------------------
TOP_K = 15
MAX_POSITION_WEIGHT = 0.10
EDGE_COST_MULTIPLE = 2.0
REBALANCE_SESSIONS = 20

# --- Gates ------------------------------------------------------------------------
# Required mean |IC| for t=2 given SD(IC) ~ 0.19 and 127 independent 20-session
# periods. At h=5 there are 533 periods and the bar falls to ~0.016.
GATE_DELTA_IC_H20 = 0.034
GATE_DELTA_IC_H5 = 0.016
HLZ_BAR_IC_H20 = 0.051  # t=3, Harvey, Liu & Zhu (2016)

TRIAL_BUDGET_PHASE1 = 24

SEED = 20261128
