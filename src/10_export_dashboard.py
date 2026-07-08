"""AMR Sentinel — Step 10: export compact JSON payload for the dashboard."""
import pandas as pd, numpy as np, json, os
OUT="/home/claude/amr_sentinel/data"; DASH="/home/claude/amr_sentinel/dashboard"
cov=json.load(open("/home/claude/amr_sentinel/outputs/coverage.json"))
pg=pd.read_parquet(f"{OUT}/panel_global.parquet")
drift=pd.read_parquet(f"{OUT}/drift_global.parquet")
rs=pd.read_parquet(f"{OUT}/risk_scores.parquet")
cty=pd.read_parquet(f"{OUT}/country_risk.parquet")
pth=pd.read_parquet(f"{OUT}/pathogen_risk.parquet")
metrics=json.load(open(f"{OUT}/model_metrics.json"))
shap_imp=pd.read_parquet(f"{OUT}/shap_importance.parquet")

def r(x,n=2):
    try:
        if pd.isna(x): return None
        return round(float(x),n)
    except: return None

# trends for combos present in drift table (well-covered)
combos=drift[["species","antibiotic"]].drop_duplicates()
trends={}
for _,c in combos.iterrows():
    key=f"{c.species}||{c.antibiotic}"
    s=pg[(pg.species==c.species)&(pg.antibiotic==c.antibiotic)&(pg.n>=30)].sort_values("year")
    if len(s)<4: continue
    trends[key]={"year":[int(y) for y in s.year],
                 "pctR":[r(v,1) for v in s.pct_R],
                 "mic":[r(v,2) for v in s.mic_mean],
                 "n":[int(v) for v in s.n]}

drift_out=drift.sort_values("wasserstein_drift",ascending=False).copy()
drift_records=[{"species":x.species,"antibiotic":x.antibiotic,"n":int(x.n_total),
   "pctR_start":r(x.pctR_start,1),"pctR_end":r(x.pctR_end,1),
   "velocity_R":r(x.velocity_R,3),"velocity_mic":r(x.velocity_mic,3),
   "wasserstein":r(x.wasserstein_drift,2),"signed_shift":r(x.signed_mic_shift,2),
   "mk_p":r(x.mk_p,4)} for x in drift_out.itertuples()]

rs_out=rs[rs.n_2024>=30].copy()
risk_records=[{"species":x.species,"antibiotic":x.antibiotic,"country":x.country,
   "drug_class":x.drug_class,"obs2024":r(x.obs_2024,1),"pred2025":r(x.pred_2025,1),
   "rise":r(x.pred_rise,1),"emergence":r(x.emergence_score,1),"burden":r(x.burden_score,1),
   "sentinel":r(x.sentinel_score,1),"n2024":int(x.n_2024)} for x in rs_out.itertuples()]

payload={
 "meta":{"n_isolates":cov["n_rows"],"n_countries":cov["n_countries"],
         "n_species":cov["n_species"],"year_min":2004,"year_max":2024,
         "n_antibiotics":47,"generated":"2025 forecast from 2004-2024 ATLAS/Vivli data"},
 "coverage_years":{int(k):v for k,v in cov["years"].items()},
 "top_countries":cov["top_countries"],
 "top_species":cov["top_species"],
 "trends":trends,
 "drift":drift_records,
 "risk":risk_records,
 "country_risk":[{"country":x.country,"sentinel":r(x.mean_sentinel,1),"emergence":r(x.mean_emergence,1),"burden":r(x.mean_burden,1),"n":int(x.n_combos)} for x in cty.itertuples()],
 "pathogen_risk":[{"species":x.species,"sentinel":r(x.mean_sentinel,1),"emergence":r(x.mean_emergence,1),"burden":r(x.mean_burden,1),"n":int(x.n_combos)} for x in pth.itertuples()],
 "metrics":metrics,
 "shap":[{"feature":x.feature,"impact":r(x.mean_abs_shap,3)} for x in shap_imp.head(15).itertuples()],
}
with open(f"{DASH}/amr_data.json","w") as f: json.dump(payload,f,separators=(",",":"))
sz=os.path.getsize(f"{DASH}/amr_data.json")/1e6
print(f"Exported dashboard payload: {sz:.2f} MB")
print(f"trends:{len(trends)}  drift:{len(drift_records)}  risk:{len(risk_records)}  countries:{len(payload['country_risk'])}  pathogens:{len(payload['pathogen_risk'])}")
