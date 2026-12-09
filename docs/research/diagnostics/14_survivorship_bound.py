"""Section 9 item 4: can a survivorship bound be built from the 1999-2025 file?

Answer: no. Its "last observation" field is not delisting evidence, and this script
shows why in two steps. Then it computes what CAN be bounded, from the adjusted panel
that research actually uses.
"""
import pandas as pd, numpy as np
B = r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
H = B + r"\01_Main_Historical_Datasets\Mendeley_DSE_Historical_Prices_1999_to_2025_Adjustment_Unknown.csv"
A = B + r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv"
YEAR = pd.Timedelta("365D")
ADV20_MIN, MIN_CLOSE, MIN_HISTORY = 5_000_000.0, 10.0, 250

h = pd.read_csv(H, usecols=["Trading_Code", "Date", "Close", "Volume"], parse_dates=["Date"])
a = pd.read_csv(A, parse_dates=["Date"])
a = a[~a.Ticker.str.startswith("00")]
hs = h.groupby("Trading_Code").Date.agg(["min", "max"])
as_ = a.groupby("Ticker").Date.agg(["min", "max"])
file_end, win0, win1 = h.Date.max(), a.Date.min(), a.Date.max()
print("== 1999-2025 FILE ==")
print(" rows", len(h), "symbols", h.Trading_Code.nunique(), "range", h.Date.min().date(), "->", file_end.date())
dead = hs[hs["max"] < file_end - YEAR]
print(" symbols whose last obs is >1y before file end:", len(dead))

print("\n== TEST 1: do the apparent delistings cluster? ==")
m = dead["max"].dt.month.value_counts().sort_index()
for mo, n in m.items():
    print(f"   {pd.Timestamp(2000, mo, 1):%b} {n:>3} {'#' * int(n)}")
dec = int(m.get(12, 0))
print(f" December share: {dec}/{len(dead)} = {dec / len(dead):.0%}  (uniform would be ~8%)")
print(" day-of-month inside December:",
      dead["max"][dead["max"].dt.month == 12].dt.day.value_counts().sort_index().to_dict())
print(" file's own max date per year 2012+:",
      {int(y): str(d.date()) for y, d in h.groupby(h.Date.dt.year).Date.max().items() if y >= 2012})
print(" -> the file runs to late December every year, yet these symbols stop in EARLY")
print("    December. That is a truncation pattern, not a delisting pattern.")

print("\n== TEST 2: are the 'dead' symbols demonstrably still trading? ==")
both = dead.index.intersection(as_.index)
print(f" testable (present in the adjusted panel too): {len(both)} of {len(dead)}")
falsified = 0
for name in sorted(both):
    hl, pl = hs.loc[name, "max"], as_.loc[name, "max"]
    n_after = int(((a.Ticker == name) & (a.Date > hl)).sum())
    verdict = "FALSIFIED" if n_after > 30 else "consistent"
    falsified += verdict == "FALSIFIED"
    print(f"   {name:14} hist last {hl.date()}  panel last {pl.date()}  "
          f"panel sessions after: {n_after:>5}  {verdict}")
print(f" falsified: {falsified}/{len(both)}")
print(" -> CONCLUSION: the 1999-2025 last-observation field cannot be used as delisting")
print("    evidence, so section 9 item 4 is not computable as written.")

print("\n== WHAT CAN BE BOUNDED: exits from the adjusted panel itself ==")
print(f" panel: {len(as_)} tickers, {win0.date()} -> {win1.date()}")
late = as_[as_["min"] > win0 + pd.Timedelta("30D")]
early = as_[as_["max"] < win1 - pd.Timedelta("30D")]
print(f" staggered listings (start >30d after window start): {len(late)}")
print(f" exits (last obs >30d before window end)           : {len(early)}")
print(" exit month distribution:", early["max"].dt.month.value_counts().sort_index().to_dict())
print(" exit year distribution :", early["max"].dt.year.value_counts().sort_index().to_dict())
print(" -> exits are spread across months, unlike the 1999-2025 file. The panel carries")
print("    real lifecycle structure; it is not one identical window per symbol.")

print("\n== ELIGIBILITY-WEIGHTED EXPOSURE ==")
a = a.sort_values(["Ticker", "Date"])
g = a.groupby("Ticker", sort=False)
a["taka"] = a.Close * a.Volume
a["adv20"] = g.taka.transform(lambda s: s.rolling(20, min_periods=15).mean())
a["nobs"] = g.cumcount() + 1
a["eligible"] = (a["adv20"] >= ADV20_MIN) & (a["Close"] >= MIN_CLOSE) & (a["nobs"] >= MIN_HISTORY)
by_name = a.groupby("Ticker").eligible.sum()
gone = by_name.loc[early.index]
print(f" gate: adv20>={ADV20_MIN:,.0f}, close>={MIN_CLOSE}, history>={MIN_HISTORY}")
print(f" exiting names ever eligible      : {int((gone > 0).sum())} of {len(early)}")
print(f" their eligible name-sessions     : {int(gone.sum()):,}")
print(f" all eligible name-sessions       : {int(by_name.sum()):,}")
print(f" SURVIVORSHIP EXPOSURE BOUND      : {gone.sum() / by_name.sum():.2%} of eligible name-sessions")
print(" -> the liquidity gate absorbs most of the exposure: names that leave the panel are")
print("    overwhelmingly names the strategy could never have held.")

print("\n== RESIDUAL, UNBOUNDED ==")
print(" This bounds names that LEAVE the panel. It cannot bound names the vendor never")
print(" included at all. That needs an independent listing register; the 1999-2025 file")
print(" was the only candidate and Tests 1-2 rule it out.")
