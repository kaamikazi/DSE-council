import pandas as pd, numpy as np
B=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
A=pd.read_csv(B+r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv",parse_dates=["Date"])
eq=A[~A.Ticker.str.startswith("00")].sort_values(["Ticker","Date"]).copy()
eq["r"]=eq.groupby("Ticker").Close.pct_change()
eq["ym"]=eq.Date.dt.to_period("M")
eq["yr"]=eq.Date.dt.year
print("== ZERO-RETURN SHARE AND CROSS-SECTIONAL DISPERSION BY YEAR ==")
t=eq.dropna(subset=["r"]).groupby("yr").agg(
  zero=("r",lambda s:round(100*float((s.abs()<1e-9).mean()),1)),
  xsec_disp=("r",lambda s:round(100*float(s.std()),2)),
  names=("Ticker","nunique"), obs=("r","size"))
print(t.to_string())
print("\n== MONTHLY ZERO-RETURN SHARE 2022-01 .. 2024-06 (floor-price window) ==")
m=eq[(eq.ym>=pd.Period("2022-01"))&(eq.ym<=pd.Period("2024-06"))].dropna(subset=["r"])
mm=m.groupby("ym").agg(zero=("r",lambda s:round(100*float((s.abs()<1e-9).mean()),1)),disp=("r",lambda s:round(100*float(s.std()),2)),n=("r","size"))
print(mm.to_string())
# cross-sectional breadth of tradable names under a liquidity filter, by year
eq["tk"]=eq.Close*pd.to_numeric(eq.Volume,errors="coerce")
eq["adv20"]=eq.groupby("Ticker").tk.transform(lambda s:s.rolling(20,min_periods=10).mean())
for thr,lbl in [(1e6,"1M BDT"),(5e6,"5M BDT")]:
    cnt=eq[eq.adv20>=thr].groupby("Date").Ticker.nunique().groupby(lambda d:d.year).median()
    print("\n median names/day with 20d ADV >= %s:"%lbl); print(cnt.astype(int).to_string())
