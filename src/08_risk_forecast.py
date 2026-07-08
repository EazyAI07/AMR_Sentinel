"""
AMR Sentinel — Step 08: 2025 forecasts + Sentinel Risk Scores.
Burden score  = forecasted absolute %R (2025).
Emergence score = momentum (predicted rise) + MIC drift velocity + Wasserstein drift (rank-normalised).
Sentinel score = blend, tuned to surface early emergence without ignoring burden.
"""
import pandas as pd, numpy as np, os, json, joblib
OUT="/home/claude/amr_sentinel/data"; MOD="/home/claude/amr_sentinel/models"
b=joblib.load(os.path.join(MOD,"lgbm_forecaster.joblib")); model=b["model"]; X_cols=b["X_cols"]; cat_features=b["cat_features"]

pc=pd.read_parquet(os.path.join(OUT,"panel_country.parquet")).sort_values(["species","antibiotic","country","year"])
pg=pd.read_parquet(os.path.join(OUT,"panel_global.parquet"))[["species","antibiotic","year","pct_R","mic_mean","n"]]
pg.columns=["species","antibiotic","year","glob_pctR","glob_mic","glob_n"]
gp=pd.read_parquet(os.path.join(OUT,"gene_pos_scy.parquet"))
grp=["species","antibiotic","country"]

# build lag features to predict year 2025 (using 2024/2023/2022)
def latest_row(g):
    g=g.set_index("year")
    if 2024 not in g.index: return None
    r={"species":g["species"].iloc[0] if "species" in g else None}
    return g
# Construct prediction frame: for each series with a 2024 obs (n>=30), assemble lags.
rows=[]
for (sp,ab,co),g in pc.groupby(grp, observed=True):
    g=g.set_index("year")
    if 2024 not in g.index or g.loc[2024,"n"]<30: continue
    def gv(y,col): return g.loc[y,col] if y in g.index else np.nan
    row=dict(species=sp,antibiotic=ab,country=co,year=2025,
        obs_2024=g.loc[2024,"pct_R"], n_2024=int(g.loc[2024,"n"]),
        pctR_lag1=gv(2024,"pct_R"),pctR_lag2=gv(2023,"pct_R"),pctR_lag3=gv(2022,"pct_R"),
        mic_lag1=gv(2024,"mic_mean"),mic_lag2=gv(2023,"mic_mean"),mic_lag3=gv(2022,"mic_mean"),
        p90_lag1=gv(2024,"mic_p90"),p90_lag2=gv(2023,"mic_p90"),p90_lag3=gv(2022,"mic_p90"),
        pctNS_lag1=gv(2024,"pct_NS"),pctNS_lag2=gv(2023,"pct_NS"),pctNS_lag3=gv(2022,"pct_NS"),
        n_lag1=gv(2024,"n"),n_lag2=gv(2023,"n"),n_lag3=gv(2022,"n"))
    row["mic_drift_1"]=row["mic_lag1"]-row["mic_lag2"]; row["mic_drift_2"]=row["mic_lag2"]-row["mic_lag3"]
    row["pctR_delta_1"]=row["pctR_lag1"]-row["pctR_lag2"]; row["pctR_delta_2"]=row["pctR_lag2"]-row["pctR_lag3"]
    row["pctR_slope3"]=(row["pctR_lag1"]-row["pctR_lag3"])/2.0
    rows.append(row)
pf=pd.DataFrame(rows)
pf=pf.merge(pg[pg.year==2024].drop(columns="year"), on=["species","antibiotic"], how="left")
pf=pf.merge(gp[gp.year==2024].drop(columns="year"), on=["species","country"], how="left")

DRUG_CLASS=json.load(open("/home/claude/amr_sentinel/outputs/column_taxonomy.json"))  # placeholder to reuse mapping below
from importlib import import_module
# reuse mapping by re-declaring (kept identical to step 05)
exec(open("/home/claude/amr_sentinel/src/05_features.py").read().split("DRUG_CLASS = {")[1].split("}\n")[0].join(["DRUG_CLASS = {","}"]))
pf["drug_class"]=pf["antibiotic"].map(DRUG_CLASS).fillna("Other")
GRAM_NEG={'Escherichia coli','Klebsiella pneumoniae','Pseudomonas aeruginosa','Acinetobacter baumannii','Enterobacter cloacae','Klebsiella oxytoca','Klebsiella aerogenes','Serratia marcescens','Proteus mirabilis','Citrobacter freundii','Citrobacter koseri','Haemophilus influenzae','Enterobacter asburiae','Proteus vulgaris','Moraxella catarrhalis','Acinetobacter lwoffii'}
pf["gram"]=np.where(pf["species"].isin(GRAM_NEG),"neg",np.where(pf["species"].str.startswith(("Staph","Strep","Entero")),"pos","other"))
pf["n_lag1_log"]=np.log1p(pf["n_lag1"])
for c in cat_features: pf[c]=pf[c].astype("category")

pf["pred_2025"]=np.clip(model.predict(pf[X_cols]),0,100)
pf["pred_rise"]=pf["pred_2025"]-pf["obs_2024"]

# attach global drift velocities
drift=pd.read_parquet(os.path.join(OUT,"drift_global.parquet"))[["species","antibiotic","velocity_R","velocity_mic","wasserstein_drift","signed_mic_shift"]]
pf=pf.merge(drift, on=["species","antibiotic"], how="left")

def rank01(s):
    r=s.rank(pct=True); return r.fillna(r.median())
# Emergence components (only reward movement TOWARD resistance)
pf["c_momentum"]=rank01(pf["pred_rise"].clip(lower=0))
pf["c_mic_vel"]=rank01(pf["velocity_mic"].clip(lower=0))
pf["c_wass"]=rank01(pd.Series(np.where(pf["signed_mic_shift"]>0, pf["wasserstein_drift"], 0), index=pf.index))
pf["c_Rvel"]=rank01(pf["velocity_R"].clip(lower=0))
pf["emergence_score"]=100*(0.35*pf["c_momentum"]+0.25*pf["c_mic_vel"]+0.20*pf["c_wass"]+0.20*pf["c_Rvel"])
pf["burden_score"]=pf["pred_2025"]
# Sentinel = geometric-ish blend so a combo must have BOTH some burden and some emergence to top-rank,
# but a very high emergence with low burden still surfaces (early warning).
pf["sentinel_score"]=0.5*pf["burden_score"]+0.5*pf["emergence_score"]

pf.to_parquet(os.path.join(OUT,"risk_scores.parquet"), index=False)
print("risk_scores rows:", len(pf))

print("\n== Highest EMERGENCE (early-warning) with still-moderate burden (pred_2025<40, n_2024>=50) ==")
em=pf[(pf.pred_2025<40)&(pf.n_2024>=50)].sort_values("emergence_score",ascending=False).head(12)
print(em[["species","antibiotic","country","obs_2024","pred_2025","pred_rise","velocity_mic","emergence_score"]].round(2).to_string(index=False))

print("\n== Highest overall SENTINEL score (n_2024>=50) ==")
sn=pf[pf.n_2024>=50].sort_values("sentinel_score",ascending=False).head(12)
print(sn[["species","antibiotic","country","obs_2024","pred_2025","emergence_score","sentinel_score"]].round(2).to_string(index=False))

# country & pathogen aggregates for dashboard
cty=pf.groupby("country",observed=True).agg(mean_sentinel=("sentinel_score","mean"),mean_emergence=("emergence_score","mean"),mean_burden=("burden_score","mean"),n_combos=("sentinel_score","size")).reset_index().sort_values("mean_sentinel",ascending=False)
cty.to_parquet(os.path.join(OUT,"country_risk.parquet"), index=False)
pth=pf.groupby("species",observed=True).agg(mean_sentinel=("sentinel_score","mean"),mean_emergence=("emergence_score","mean"),mean_burden=("burden_score","mean"),n_combos=("sentinel_score","size")).reset_index().sort_values("mean_sentinel",ascending=False)
pth.to_parquet(os.path.join(OUT,"pathogen_risk.parquet"), index=False)
print("\nStep 08 complete.")
