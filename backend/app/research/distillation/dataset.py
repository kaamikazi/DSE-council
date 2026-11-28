"""Panel loading, validation and the global session calendar."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from app.research.distillation import config as C


@dataclass(frozen=True)
class DatasetManifest:
    path: str
    sha256: str
    rows: int
    tickers: int
    first_date: str
    last_date: str
    sessions: int
    duplicate_keys: int
    nulls: int

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "rows": self.rows,
            "tickers": self.tickers,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "sessions": self.sessions,
            "duplicate_keys": self.duplicate_keys,
            "nulls": self.nulls,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_panel(path: Path | None = None, *, verify_hash: bool = False) -> tuple[pd.DataFrame, DatasetManifest]:
    """Load the adjusted panel and assert the invariants the audit established.

    Raises if the file does not look like the dataset the research design was built
    on. This is the guard against silently substituting the 1999-2025 file, which
    carries 68,739 duplicate (symbol, date) keys.
    """
    src = path or C.PANEL_CSV
    if not src.exists():
        raise FileNotFoundError(f"research panel not found: {src}")

    frame = pd.read_csv(src, parse_dates=["Date"])
    expected_columns = {"Date", "Ticker", "Open", "High", "Low", "Close", "Volume"}
    missing = expected_columns - set(frame.columns)
    if missing:
        raise ValueError(f"panel missing columns: {sorted(missing)}")

    duplicate_keys = int(frame.duplicated(["Ticker", "Date"]).sum())
    nulls = int(frame.isna().sum().sum())
    manifest = DatasetManifest(
        path=str(src),
        sha256=sha256_file(src) if verify_hash else "not_computed",
        rows=len(frame),
        tickers=int(frame.Ticker.nunique()),
        first_date=str(frame.Date.min().date()),
        last_date=str(frame.Date.max().date()),
        sessions=int(frame.Date.nunique()),
        duplicate_keys=duplicate_keys,
        nulls=nulls,
    )

    if duplicate_keys:
        raise ValueError(
            f"panel has {duplicate_keys} duplicate (Ticker, Date) keys; this is not the "
            "adjusted research panel. Refusing to proceed."
        )
    if nulls:
        raise ValueError(f"panel has {nulls} null cells; refusing to proceed.")
    if manifest.rows != C.EXPECTED_PANEL_ROWS:
        raise ValueError(f"panel has {manifest.rows} rows, expected {C.EXPECTED_PANEL_ROWS}")
    if manifest.sessions != C.EXPECTED_PANEL_SESSIONS:
        raise ValueError(f"panel has {manifest.sessions} sessions, expected {C.EXPECTED_PANEL_SESSIONS}")

    return frame, manifest


def equities(frame: pd.DataFrame) -> pd.DataFrame:
    """Equity rows only, numerics coerced, sorted, with a global session ordinal.

    The session ordinal is the backbone of every later guarantee: horizons, purges and
    embargoes are all counted in sessions, never in calendar days or in observed rows
    for a single ticker.
    """
    out = frame[~frame.Ticker.str.startswith(C.INDEX_PREFIX)].copy()
    for column in ("Open", "High", "Low", "Close", "Volume"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out = out.sort_values(["Ticker", "Date"], kind="mergesort").reset_index(drop=True)

    sessions = session_index(frame)
    out["ord"] = out.Date.map(sessions).astype("int32")
    return out


def session_index(frame: pd.DataFrame) -> pd.Series:
    """date -> global session ordinal, over every session in the panel."""
    dates = pd.Index(np.sort(frame.Date.unique()))
    return pd.Series(np.arange(len(dates), dtype="int32"), index=dates)


def market_series(frame: pd.DataFrame) -> pd.DataFrame:
    """DSEX index series with its own return and trailing volatility."""
    index = frame[frame.Ticker == C.MARKET_INDEX].sort_values("Date").copy()
    for column in ("Open", "High", "Low", "Close"):
        index[column] = pd.to_numeric(index[column], errors="coerce")
    index["mkt_ret"] = index.Close.pct_change()
    index["mkt_vol_20"] = index.mkt_ret.rolling(20, min_periods=15).std()
    index["mkt_mom_60"] = index.Close.pct_change(60)
    index["mkt_dd"] = index.Close / index.Close.cummax() - 1.0
    return index[["Date", "mkt_ret", "mkt_vol_20", "mkt_mom_60", "mkt_dd"]]


def closure_boundary_ords(frame: pd.DataFrame) -> list[int]:
    """Session ordinals immediately BEFORE each market closure.

    A label window that starts at or before one of these and ends after it spans a
    period in which the market was shut. Those labels are invalid, not merely noisy.
    """
    sessions = session_index(frame)
    out: list[int] = []
    for start, _end in C.CLOSURE_SPANS:
        before = sessions[sessions.index < pd.Timestamp(start)]
        if len(before):
            out.append(int(before.iloc[-1]))
    return out
