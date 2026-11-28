import pandas as pd, numpy as np
B=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
A=pd.read_csv(B+r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv",parse_dates=["Date"])
A=A[A.Date<="2023-12-31"]
eq=A[~A.Ticker.str.startswith("00")].sort_values(["Ticker","Date"]).copy()
for c in ["Open","High","Low","Close"]: eq[c]=pd.to_numeric(eq[c],errors="coerce")
eq["pc"]=eq.groupby("Ticker").Close.shift(1)
eq["r"]=eq.Close/eq.pc-1
d=eq.dropna(subset=["r"])
print("== Is the daily limit a function of PRICE LEVEL? 99.5th pct of |r| by prior-close bucket ==")
bk=pd.cut(d.pc,[0,50,100,200,500,1000,2000,1e9],labels=["<50","50-100","100-200","200-500","500-1k","1k-2k",">2k"])
t=d.groupby(bk,observed=True).r.agg(p99_5=lambda s:round(100*float(s.abs().quantile(.995)),2),
                                    p99_9=lambda s:round(100*float(s.abs().quantile(.999)),2),
                                    maxabs=lambda s:round(100*float(s.abs().max()),1), n="size")
print(t.to_string())
print("\n== Is it TIME-VARYING? yearly 99.5/99.9 pct of |r| and of signed up/down tails ==")
d2=d.copy(); d2["yr"]=d2.Date.dt.year
t2=d2.groupby("yr").r.agg(up99_9=lambda s:round(100*float(s.quantile(.999)),2),
                          dn99_9=lambda s:round(100*float(s.quantile(.001)),2),
                          up_p995=lambda s:round(100*float(s.quantile(.995)),2),
                          dn_p995=lambda s:round(100*float(s.quantile(.005)),2))
print(t2.to_string())
print("\n== Mass at round limits, by year (|r| within 0.15pp of value) ==")
rows=[]
for yr,g in d2.groupby("yr"):
    a=g.r.abs()
    rows.append({"yr":yr,"at2%":round(100*float(((a-.02).abs()<.0015).mean()),2),
                 "at5%":round(100*float(((a-.05).abs()<.0015).mean()),2),
                 "at8.75%":round(100*float(((a-.0875).abs()<.0015).mean()),2),
                 "at10%":round(100*float(((a-.10).abs()<.0015).mean()),2),
                 "zero":round(100*float((a<1e-9).mean()),1),
                 "lock_HL":round(100*float((g.High==g.Low).mean()),2)})
print(pd.DataFrame(rows).to_string(index=False))
print("\n== Asymmetry check 2022H2-2023: share of days at -2% vs +2% ==")
w=d2[(d2.Date>="2022-07-01")&(d2.Date<="2023-12-31")]
print("  r within 0.15pp of -2.00%%: %.2f%%"%(100*((w.r+.02).abs()<.0015).mean()))
print("  r within 0.15pp of +2.00%%: %.2f%%"%(100*((w.r-.02).abs()<.0015).mean()))
print("  r exactly 0            : %.2f%%"%(100*(w.r.abs()<1e-9).mean()))
