import pandas as pd, numpy as np
B=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
A=pd.read_csv(B+r"\02_Adjusted_Data\Mendeley_DSE_Historical_Prices_Adjusted_2012_to_2026.csv",parse_dates=["Date"])
A=A[A.Date<="2023-12-31"]
eq=A[~A.Ticker.str.startswith("00")].sort_values(["Ticker","Date"]).copy()
for c in ["Close"]: eq[c]=pd.to_numeric(eq[c],errors="coerce")
eq["pc"]=eq.groupby("Ticker").Close.shift(1)
eq["r"]=eq.Close/eq.pc-1
eq["chg"]=(eq.Close-eq.pc)
d=eq.dropna(subset=["r"])
near2=d[(d.r.abs()-.02).abs()<.0015]
print("rows with |r| ~ 2.00%%: %d (%.2f%% of all)"%(len(near2),100*len(near2)/len(d)))
print("\nprior-close distribution of those rows:")
print(near2.pc.describe(percentiles=[.05,.25,.5,.75,.95]).round(2).to_string())
print("\nabsolute price change on those rows (top 8 values):")
print(near2.chg.abs().round(3).value_counts().head(8).to_string())
print("\nTICK TEST: is a 1-tick move == 2%% there? ratio |chg| / 0.10 :")
print((near2.chg.abs()/0.10).round(2).value_counts().head(6).to_string())
print("\nFor comparison, the whole sample's |price change| top values:")
print(d.chg.abs().round(3).value_counts().head(8).to_string())
print("\nOne-tick share of all moves (|chg| == 0.10): %.2f%%"%(100*float((d.chg.abs().round(3)==0.10).mean())))
print("Prior close == 5.00 exactly, share of near-2%% rows: %.1f%%"%(100*float((near2.pc.round(2)==5.00).mean())))
print("Prior close <= 20, share of near-2%% rows: %.1f%%"%(100*float((near2.pc<=20).mean())))
