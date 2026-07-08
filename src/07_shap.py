"""AMR Sentinel — Step 07: SHAP explainability on the forecaster."""
import pandas as pd, numpy as np, os, json, joblib, shap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT="/home/claude/amr_sentinel/data"; MOD="/home/claude/amr_sentinel/models"; FIG="/home/claude/amr_sentinel/figures"
b = joblib.load(os.path.join(MOD,"lgbm_forecaster.joblib"))
model=b["model"]; X_cols=b["X_cols"]; cat_features=b["cat_features"]
feat = pd.read_parquet(os.path.join(OUT,"forecast_features.parquet"))
for c in cat_features: feat[c]=feat[c].astype("category")
feat["n_lag1_log"]=np.log1p(feat["n_lag1"])
test = feat[feat["year"].isin([2023,2024])]
Xte = test[X_cols].copy()
samp = Xte.sample(min(5000,len(Xte)), random_state=1)

expl = shap.TreeExplainer(model.booster_)
sv = expl.shap_values(samp)
mean_abs = np.abs(sv).mean(0)
imp = pd.DataFrame({"feature":X_cols,"mean_abs_shap":mean_abs}).sort_values("mean_abs_shap",ascending=False)
imp.to_parquet(os.path.join(OUT,"shap_importance.parquet"), index=False)
imp.to_json(os.path.join(OUT,"shap_importance.json"), orient="records")
print("Top 15 by mean |SHAP| (percentage points of %R attributed):")
print(imp.head(15).to_string(index=False))

# beeswarm
plt.figure()
shap.summary_plot(sv, samp, max_display=15, show=False)
plt.tight_layout(); plt.savefig(os.path.join(FIG,"shap_beeswarm.png"), dpi=130, bbox_inches="tight"); plt.close()
# bar
plt.figure(figsize=(8,6))
top=imp.head(15).iloc[::-1]
plt.barh(top["feature"], top["mean_abs_shap"], color="#b5651d")
plt.xlabel("Mean |SHAP| (percentage points of forecast %R)")
plt.title("AMR Sentinel — Global drivers of next-year resistance forecast")
plt.tight_layout(); plt.savefig(os.path.join(FIG,"shap_bar.png"), dpi=130, bbox_inches="tight"); plt.close()
print("\nSaved SHAP figures. Step 07 complete.")
