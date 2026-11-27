"""Build data/softs.parquet: continuous price + front settlement (USD) per market."""
from pathlib import Path
import pandas as pd

SRC = Path(__file__).resolve().parents[2] / "LSEG" / "VaR" / "Database"
OUT = Path(__file__).resolve().parent / "data" / "softs.parquet"
MKTS = {"KC": "KC", "RC": "RC", "CC": "CC", "LCC": "LCC", "SB": "SB", "CT": "CT", "LSU": "LSU"}
GBP = {"LCC"}


def front(code: str) -> pd.DataFrame:
    raw = pd.read_parquet(SRC / f"{code.lower()}_futures.parquet", columns=["Date", "FND", "settlement", "ice_symbol"])
    raw["Date"], raw["FND"] = pd.to_datetime(raw["Date"]), pd.to_datetime(raw["FND"])
    raw = raw.dropna(subset=["settlement"])
    f = (raw[raw["FND"] >= raw["Date"]].sort_values(["Date", "FND"])
         .groupby("Date")[["settlement", "ice_symbol"]].first())
    if code in GBP:
        fx = pd.read_parquet(SRC / "gbpusd.parquet", columns=["Date", "GBPUSD"])
        fx = fx.assign(Date=pd.to_datetime(fx["Date"])).set_index("Date")["GBPUSD"].sort_index()
        f["settlement"] *= fx.reindex(f.index).ffill().bfill().values
    return f


cols = {}
for m, src in MKTS.items():
    px = pd.read_parquet(SRC / f"rollex_{src}.parquet")["rollex_px"]
    px.index = pd.to_datetime(px.index)
    fr = front(src)
    cols[f"{m}_px"] = px
    cols[f"{m}_usd"] = fr["settlement"]
    cols[f"{m}_ct"] = fr["ice_symbol"]
df = pd.DataFrame(cols).sort_index()
df.index.name = "Date"
OUT.parent.mkdir(exist_ok=True)
df.to_parquet(OUT)
print(df.shape, df.index.min().date(), df.index.max().date())

# ── Regimes: out-of-sample HMM probabilities (quarterly refit on the prior 5 years) ──
import json
import numpy as np
import engine as E

rows, models = [], {}
for m in MKTS:
    px = df[f"{m}_px"].dropna()
    r = np.log(px).diff()
    X = pd.DataFrame({"ret": r * 100, "vol": r.rolling(20).std() * np.sqrt(252) * 100}).dropna()
    M, p = E.walk_forward(X.values, X.index)
    keep = ~np.isnan(p[:, 0])
    rows.append(X[keep].assign(market=m, p0=p[keep, 0], p1=p[keep, 1], p2=p[keep, 2]))
    models[m] = {k: np.asarray(v).tolist() for k, v in M.items() if k != "ll"}
    print("regimes", m, X.index[keep][0].date())
pd.concat(rows).rename_axis("Date").reset_index().to_parquet(OUT.parent / "regimes.parquet")
(OUT.parent / "regimes_model.json").write_text(json.dumps(models))
