import pandas as pd, numpy as np
BASE=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
p=BASE+r"\01_Main_Historical_Datasets\Mendeley_DSE_Historical_Prices_1999_to_2025_Adjustment_Unknown.csv"
df=pd.read_csv(p,parse_dates=["Date"])
print("FILE: 1999-2025 adjustment-unknown")
print("rows",len(df),"symbols",df.Trading_Code.nunique())
print("date range",df.Date.min().date(),"->",df.Date.max().date())
print("unique dates",df.Date.nunique())
print("dupes(sym,date)",df.duplicated(["Trading_Code","Date"]).sum())
print("nulls\n",df.isna().sum().to_string())
# per-symbol span
g=df.groupby("Trading_Code").agg(n=("Date","size"),first=("Date","min"),last=("Date","max"))
print("\nper-symbol obs: median",int(g.n.median()),"p10",int(g.n.quantile(.1)),"p90",int(g.n.quantile(.9)),"max",int(g.n.max()))
print("symbols with >=1000 obs:",(g.n>=1000).sum())
print("symbols with >=2000 obs:",(g.n>=2000).sum())
print("\nlast-date distribution (top 8) -> delisting evidence:")
print(g.last.dt.to_period("Y").value_counts().sort_index().to_string())
print("\nfirst-date distribution by year:")
print(g.first.dt.to_period("Y").value_counts().sort_index().to_string())
# obs per year
df["yr"]=df.Date.dt.year
print("\nobs & active symbols per year:")
yy=df.groupby("yr").agg(obs=("Close","size"),syms=("Trading_Code","nunique"),dates=("Date","nunique"))
print(yy.to_string())
