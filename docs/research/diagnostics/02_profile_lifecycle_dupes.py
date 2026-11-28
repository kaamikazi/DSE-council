import pandas as pd, numpy as np
BASE=r"E:\DSE AutoTrader\Thesis Dataset - Private Faculty Review"
p=BASE+r"\01_Main_Historical_Datasets\Mendeley_DSE_Historical_Prices_1999_to_2025_Adjustment_Unknown.csv"
df=pd.read_csv(p,parse_dates=["Date"])
g=df.groupby("Trading_Code").agg(n=("Date","size"),d0=("Date","min"),d1=("Date","max"))
print("last-obs year counts (delisting/stale evidence):")
print(g.d1.dt.year.value_counts().sort_index().to_string())
print("\nfirst-obs year counts (new listings):")
print(g.d0.dt.year.value_counts().sort_index().to_string())
df["yr"]=df.Date.dt.year
yy=df.groupby("yr").agg(obs=("Close","size"),syms=("Trading_Code","nunique"),dates=("Date","nunique"))
print("\nper-year obs/symbols/dates:"); print(yy.to_string())
# duplicate structure
dmask=df.duplicated(["Trading_Code","Date"],keep=False)
dd=df[dmask]
print("\nduplicate rows:",len(dd),"affected symbols:",dd.Trading_Code.nunique(),"affected dates:",dd.Date.nunique())
print("dup year spread:"); print(dd.Date.dt.year.value_counts().sort_index().head(30).to_string())
# are duplicates identical?
exact=dd.duplicated(subset=list(df.columns[:-1]),keep=False).sum()
print("rows that are exact full-row dupes:",exact)
ex=dd.groupby(["Trading_Code","Date"]).agg(nc=("Close","nunique")).reset_index()
print("dup groups with CONFLICTING closes:",(ex.nc>1).sum(),"of",len(ex))
print(dd[dd.Trading_Code==dd.Trading_Code.iloc[0]].sort_values("Date").head(8).to_string())
