import pandas as pd, numpy as np
B=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
A=pd.read_csv(B+r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv",parse_dates=["Date"])
U=pd.read_csv(B+r"\03_Unadjusted_Data\Mendeley_DSE_Historical_Prices_Unadjusted_2012_to_2026.csv",parse_dates=["Date"])
for nm,d in [("ADJUSTED",A),("UNADJUSTED",U)]:
    print("==",nm,"==")
    print(" rows",len(d),"tickers",d.Ticker.nunique(),"range",d.Date.min().date(),d.Date.max().date(),"dates",d.Date.nunique())
    print(" dup(tkr,date)",d.duplicated(["Ticker","Date"]).sum(),"nulls",d.isna().sum().sum())
    print(" zero-volume rows: %.2f%%"%(100*(pd.to_numeric(d.Volume,errors='coerce')==0).mean()))
# adjusted vs unadjusted divergence
m=A.merge(U,on=["Date","Ticker"],suffixes=("_a","_u"))
m["rel"]=(m.Close_a-m.Close_u).abs()/m.Close_u.replace(0,np.nan)
print("\n== ADJ vs UNADJ (merged %d rows) =="%len(m))
print(" identical closes: %.2f%%"%(100*(m.rel<1e-9).mean()))
print(" rel diff >1%%: %.2f%%   >10%%: %.2f%%  >50%%: %.2f%%"%(100*(m.rel>.01).mean(),100*(m.rel>.10).mean(),100*(m.rel>.50).mean()))
pt=m.groupby("Ticker").rel.apply(lambda s:(s>.01).mean())
print(" tickers where >1%% of days differ materially:",(pt>.01).sum(),"of",m.Ticker.nunique())
# liquidity + return behaviour on adjusted equities (drop index codes)
eq=A[~A.Ticker.str.startswith("00")].copy()
eq=eq.sort_values(["Ticker","Date"])
eq["Close"]=pd.to_numeric(eq.Close,errors="coerce"); eq["Volume"]=pd.to_numeric(eq.Volume,errors="coerce")
eq["r"]=eq.groupby("Ticker").Close.pct_change()
print("\n== EQUITY RETURN / LIQUIDITY PROFILE (adjusted, %d tickers) =="%eq.Ticker.nunique())
r=eq.r.dropna()
print(" obs with return: %d"%len(r))
print(" zero-return days: %.2f%%"%(100*(r.abs()<1e-9).mean()))
print(" |r|<0.1%%: %.2f%%"%(100*(r.abs()<.001).mean()))
print(" zero-volume days: %.2f%%"%(100*(eq.Volume==0).mean()))
print(" return quantiles: ",{q:round(float(r.quantile(q)),4) for q in [.001,.01,.05,.5,.95,.99,.999]})
print(" |r|>9.5%% (circuit-band-ish): %.3f%%"%(100*(r.abs()>.095).mean()))
print(" |r|>40%% (likely unadj corp action): %.4f%%"%(100*(r.abs()>.40).mean()))
# per-ticker zero-return share distribution = Lesmond/Bekaert proxy
z=eq.groupby("Ticker").r.apply(lambda s:(s.abs()<1e-9).mean())
print("\n per-ticker zero-return share: median %.3f p25 %.3f p75 %.3f p95 %.3f"%(z.median(),z.quantile(.25),z.quantile(.75),z.quantile(.95)))
print(" tickers with >30%% zero-return days:",(z>.30).sum(),"| >50%%:",(z>.5).sum())
# turnover in taka
eq["tk"]=eq.Close*eq.Volume
med=eq.groupby("Ticker").tk.median()
print("\n median daily taka turnover per ticker: p10 %.0f  median %.0f  p90 %.0f"%(med.quantile(.1),med.median(),med.quantile(.9)))
print(" tickers with median turnover < 1,000,000 BDT:",(med<1e6).sum(),"of",len(med))
# cross-sectional breadth per date
bd=eq.groupby("Date").Ticker.nunique()
print("\n names per date: min %d median %d max %d"%(bd.min(),bd.median(),bd.max()))
print(" dates with >=100 names: %d of %d"%((bd>=100).sum(),len(bd)))
