import pandas as pd, numpy as np
B=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
A=pd.read_csv(B+r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv",parse_dates=["Date"])
# DEVELOPMENT ERA ONLY. Nothing after 2023-12-31 is touched.
A=A[A.Date<="2023-12-31"]
eq=A[~A.Ticker.str.startswith("00")].sort_values(["Ticker","Date"]).copy()
eq["Close"]=pd.to_numeric(eq.Close,errors="coerce"); eq["Volume"]=pd.to_numeric(eq.Volume,errors="coerce")
eq["High"]=pd.to_numeric(eq.High,errors="coerce"); eq["Low"]=pd.to_numeric(eq.Low,errors="coerce")
g=eq.groupby("Ticker")
eq["r1"]=g.Close.pct_change()
eq["tk"]=eq.Close*eq.Volume
eq["adv20"]=g.tk.transform(lambda s:s.rolling(20,min_periods=15).mean())
# ---- signals (all strictly backward-looking) ----
eq["mom20"]=g.Close.transform(lambda s:s.pct_change(20))
eq["mom60"]=g.Close.transform(lambda s:s.pct_change(60))
eq["mom120"]=g.Close.transform(lambda s:s.pct_change(120))
eq["rev5"]=-g.Close.transform(lambda s:s.pct_change(5))
eq["vol20"]=g.r1.transform(lambda s:s.rolling(20,min_periods=15).std())
eq["lowvol"]=-eq.vol20
eq["illiq"]=(eq.r1.abs()/eq.tk.replace(0,np.nan))            # Amihud
eq["amihud20"]=g.illiq.transform(lambda s:s.rolling(20,min_periods=15).mean())
eq["zret20"]=g.r1.transform(lambda s:s.abs().lt(1e-9).rolling(20,min_periods=15).mean())
eq["ma50dist"]=eq.Close/g.Close.transform(lambda s:s.rolling(50,min_periods=40).mean())-1
eq["rng20"]=g.apply(lambda d:((d.High-d.Low)/d.Close).rolling(20,min_periods=15).mean(),include_groups=False).reset_index(level=0,drop=True)
# ---- forward targets ----
for h in (5,20):
    eq["f%d"%h]=g.Close.transform(lambda s:s.shift(-h)/s-1)
SIG=["mom20","mom60","mom120","rev5","lowvol","ma50dist","zret20","amihud20","rng20"]
u=eq[(eq.adv20>=5e6)].dropna(subset=SIG+["f5","f20"]).copy()
print("DEV ERA 2012-10..2023-12 | liquid universe (20d ADV>=5M BDT)")
print("rows %d | dates %d | tickers %d | median names/date %d"%(len(u),u.Date.nunique(),u.Ticker.nunique(),u.groupby("Date").size().median()))
def dailyic(df,s,t):
    d=df[["Date",s,t]].copy()
    d["rs"]=d.groupby("Date")[s].rank(); d["rt"]=d.groupby("Date")[t].rank()
    def pc(x):
        if len(x)<30: return np.nan
        a=x.rs.values; b=x.rt.values
        sa=a.std(); sb=b.std()
        if sa==0 or sb==0: return np.nan
        return float(((a-a.mean())*(b-b.mean())).mean()/(sa*sb))
    return d.groupby("Date")[["rs","rt"]].apply(pc)
res={}
for h in (5,20):
    print("\n== DAILY CROSS-SECTIONAL SPEARMAN IC vs forward %dd return =="%h)
    print(" %-10s %8s %8s %8s %8s"%("signal","meanIC","stdIC","ICt","hitrate"))
    for s in SIG:
        ic=dailyic(u,s,"f%d"%h).dropna()
        res[(h,s)]=ic
        # Newey-West-ish: effective n = n/h for overlapping targets
        n_eff=len(ic)/h
        t=ic.mean()/(ic.std()/np.sqrt(n_eff)) if ic.std()>0 else np.nan
        print(" %-10s %8.4f %8.4f %8.2f %7.1f%%"%(s,ic.mean(),ic.std(),t,100*(ic>0).mean()))
print("\n== IC TIME-SERIES CORRELATION BETWEEN SIGNALS (h=20) -> complementarity test ==")
M=pd.DataFrame({s:res[(20,s)] for s in SIG}).dropna()
print(M.corr().round(2).to_string())
print("\n== RAW SIGNAL CROSS-SECTIONAL RANK CORRELATION (pooled, h=20 universe) ==")
ru=u[["Date"]+SIG].copy()
for c in SIG: ru[c]=ru.groupby("Date")[c].rank(pct=True)
print(ru[SIG].corr().round(2).to_string())
print("\n== IC BY REGIME (h=20, mom60) ==")
u2=u.copy(); u2["yr"]=u2.Date.dt.year
for s in ["mom60","lowvol","rev5","zret20"]:
    ic=res[(20,s)]; byy=ic.groupby(ic.index.year).mean()
    print(" %-9s"%s, " ".join("%d:%+.3f"%(y,v) for y,v in byy.items()))
