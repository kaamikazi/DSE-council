import pandas as pd, numpy as np
B=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
A=pd.read_csv(B+r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv",parse_dates=["Date"])
eq=A[~A.Ticker.str.startswith("00")].copy()
alld=np.sort(A.Date.unique())
g=eq.groupby("Ticker").agg(n=("Date","size"),d0=("Date","min"),d1=("Date","max"))
print("== LIFECYCLE / SURVIVORSHIP in 486-ticker adjusted file ==")
print(" total dates in file:",len(alld))
print(" first-obs year counts:"); print(g.d0.dt.year.value_counts().sort_index().to_string())
print(" last-obs year counts:"); print(g.d1.dt.year.value_counts().sort_index().to_string())
print(" tickers present on BOTH first and last file date:",((g.d0==alld[0])&(g.d1==alld[-1])).sum())
print(" tickers whose span covers whole file but with gaps (n < #dates in span):")
span=eq.groupby("Ticker").apply(lambda d: ((alld>=d.Date.min())&(alld<=d.Date.max())).sum(),include_groups=False)
gap=span-g.n
print("  median internal missing sessions:",int(gap.median()),"p90:",int(gap.quantile(.9)),"max:",int(gap.max()))
print("  tickers with >60 missing sessions inside own span (suspension-like):",(gap>60).sum())
# COVID / trading halt detection: gaps in calendar
d=pd.Series(alld)
dd=d.diff().dt.days.dropna()
print("\n== CALENDAR GAPS (>5 calendar days between consecutive sessions) ==")
big=pd.DataFrame({"prev":d.shift(1),"next":d,"gap":dd})
big=big[big.gap>5].sort_values("gap",ascending=False)
print(big.head(10).to_string(index=False))
# index regime
ix=A[A.Ticker=="00DSEX"].sort_values("Date").copy()
ix["r"]=ix.Close.pct_change()
ix["yr"]=ix.Date.dt.year
print("\n== DSEX ANNUAL (adjusted) ==")
print(ix.groupby("yr").agg(ret=("r",lambda s:round(float((1+s).prod()-1)*100,1)),vol=("r",lambda s:round(float(s.std()*np.sqrt(250))*100,1)),n=("r","size")).to_string())
