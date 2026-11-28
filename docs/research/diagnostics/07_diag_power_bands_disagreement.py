import pandas as pd, numpy as np
B=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
A=pd.read_csv(B+r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv",parse_dates=["Date"])
A=A[A.Date<="2023-12-31"]
eq=A[~A.Ticker.str.startswith("00")].sort_values(["Ticker","Date"]).copy()
for c in ["Open","High","Low","Close","Volume"]: eq[c]=pd.to_numeric(eq[c],errors="coerce")
g=eq.groupby("Ticker")
eq["r1"]=g.Close.pct_change()
eq["tk"]=eq.Close*eq.Volume
eq["adv20"]=g.tk.transform(lambda s:s.rolling(20,min_periods=15).mean())
u=eq[eq.adv20>=5e6].copy()
print("== 1. CIRCUIT BAND / LIMIT STRUCTURE (liquid dev universe) ==")
r=u.r1.dropna()
for b in [0.02,0.0499,0.0999,0.10]:
    print("   |r1| within 0.2pp of %.2f%%: %.3f%% of days"%(100*b,100*((r.abs()-b).abs()<0.002).mean()))
print("   locked days (High==Low): %.2f%%"%(100*(u.High==u.Low).mean()))
print("   next-open gap beyond +/-9.5%%: %.2f%%"%(100*(( (u.Open/g.Close.shift(1).reindex(u.index)) -1).abs()>0.095).mean()))
print("\n== 2. EXECUTABILITY: zero-volume / suspension at next session ==")
eq["nextvol"]=g.Volume.shift(-1); eq["nextopen"]=g.Open.shift(-1)
uu=eq[eq.adv20>=5e6]
print("   next-day volume==0: %.3f%%"%(100*(uu.nextvol==0).mean()))
print("   next-day row missing entirely (suspension/halt): %.2f%%"%(100*uu.nextopen.isna().mean()))
print("\n== 3. STATISTICAL POWER ==")
nd=u.Date.nunique(); nn=int(u.groupby("Date").size().median())
for h in (1,5,20):
    print("   h=%2dd: %d dates -> %d non-overlapping periods; %d name-periods"%(h,nd,nd//h,(nd//h)*nn))
print("   Needed |IC| for t=2.0 at h=20 (indep periods=%d, sd(IC)=0.19): %.3f"%(nd//20, 2.0*0.19/np.sqrt(nd//20)))
print("   Needed |IC| for t=3.0 (Harvey-Liu-Zhu multiple-testing bar): %.3f"%(3.0*0.19/np.sqrt(nd//20)))
print("\n== 4. DISAGREEMENT DIAGNOSTIC (RQ4) ==")
u=u.copy()
u["mom60"]=g.Close.transform(lambda s:s.pct_change(60)).reindex(u.index)
u["rev5"]=-g.Close.transform(lambda s:s.pct_change(5)).reindex(u.index)
u["vol20"]=g.r1.transform(lambda s:s.rolling(20,min_periods=15).std()).reindex(u.index)
u["lowvol"]=-u.vol20
u["f20"]=g.Close.transform(lambda s:s.shift(-20)/s-1).reindex(u.index)
u=u.dropna(subset=["mom60","rev5","lowvol","f20"])
for c in ["mom60","rev5","lowvol"]:
    u["z_"+c]=u.groupby("Date")[c].rank(pct=True)
u["disagree"]=u[["z_mom60","z_rev5","z_lowvol"]].std(axis=1)
u["consensus"]=u[["z_mom60","z_rev5","z_lowvol"]].mean(axis=1)
u["absf"]=u.f20.abs()
q=pd.qcut(u.disagree,5,labels=False)
t=u.groupby(q).agg(mean_absf=("absf","mean"),mean_f=("f20","mean"),n=("f20","size"))
print("   forward 20d |return| and mean return by signal-disagreement quintile:")
print(t.assign(mean_absf=lambda d:(100*d.mean_absf).round(2),mean_f=lambda d:(100*d.mean_f).round(2)).to_string())
# does disagreement predict IC quality? per-date
pd_=u.groupby("Date").apply(lambda d: pd.Series({
  "dis":d.disagree.mean(),
  "ic":np.corrcoef(d.consensus.rank(),d.f20.rank())[0,1] if len(d)>=30 and d.f20.std()>0 else np.nan}),include_groups=False).dropna()
hi=pd_.dis>pd_.dis.median()
print("   consensus-signal IC on HIGH-disagreement dates: %+.4f (n=%d)"%(pd_.ic[hi].mean(),hi.sum()))
print("   consensus-signal IC on LOW -disagreement dates: %+.4f (n=%d)"%(pd_.ic[~hi].mean(),(~hi).sum()))
print("   corr(date-level disagreement, date-level IC): %+.3f"%np.corrcoef(pd_.dis,pd_.ic)[0,1])
