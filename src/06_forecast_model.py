"""
AMR Sentinel — Step 06: LightGBM one-step-ahead %R forecaster.
Strict temporal validation. Benchmarked vs naive persistence (pctR_lag1).
"""
import pandas as pd, numpy as np, os, json, joblib
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

OUT = "/home/claude/amr_sentinel/data"; MOD = "/home/claude/amr_sentinel/models"
feat = pd.read_parquet(os.path.join(OUT, "forecast_features.parquet"))

num_features = ["pctR_lag1","pctR_lag2","pctR_lag3","mic_lag1","mic_lag2","mic_lag3",
    "p90_lag1","p90_lag2","p90_lag3","pctNS_lag1","pctNS_lag2","pctNS_lag3",
    "n_lag1","n_lag2","n_lag3","mic_drift_1","mic_drift_2","pctR_delta_1","pctR_delta_2",
    "pctR_slope3","glob_pctR","glob_mic","glob_n",
    "gene_NDM","gene_KPC","gene_OXA","gene_VIM","gene_IMP","gene_CTX-M-1","gene_CTX-M-9",
    "gene_SHV","gene_TEM","gene_CMY2","gene_DHA","gene_AMPC","gene_carbapenemase_max"]
num_features = [c for c in num_features if c in feat.columns]
cat_features = ["species","antibiotic","country","drug_class","gram"]
for c in cat_features:
    feat[c] = feat[c].astype("category")
feat["n_lag1_log"] = np.log1p(feat["n_lag1"]); num_features.append("n_lag1_log")

X_cols = num_features + cat_features
feat["w"] = np.log1p(feat["target_n"])

# temporal split
train = feat[feat["year"] <= 2021]
valid = feat[feat["year"] == 2022]
test  = feat[feat["year"].isin([2023,2024])]
print(f"train {len(train):,} | valid {len(valid):,} | test {len(test):,}")

def prep(d):
    X = d[X_cols].copy()
    return X, d["target_pctR"].values, d["w"].values

Xtr,ytr,wtr = prep(train); Xva,yva,wva = prep(valid); Xte,yte,wte = prep(test)

params = dict(objective="regression_l1", n_estimators=1200, learning_rate=0.02,
              num_leaves=64, min_child_samples=60, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.7, reg_lambda=2.0, reg_alpha=1.0, random_state=42, n_jobs=-1)
model = lgb.LGBMRegressor(**params)
model.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva,yva)],
          eval_metric="l1", categorical_feature=cat_features,
          callbacks=[lgb.early_stopping(60), lgb.log_evaluation(0)])

def evaluate(name, X, y, d):
    pred = np.clip(model.predict(X), 0, 100)
    naive = np.clip(d["pctR_lag1"].values, 0, 100)   # persistence baseline
    mae_m = mean_absolute_error(y, pred); mae_n = mean_absolute_error(y, naive)
    r2_m = r2_score(y, pred); r2_n = r2_score(y, naive)
    # escalation detection: label = %R rose >=5 pts vs last year; score = predicted rise
    esc = (y - naive >= 5).astype(int)
    pred_rise = pred - naive
    auc = roc_auc_score(esc, pred_rise) if esc.sum()>5 and esc.sum()<len(esc) else np.nan
    print(f"\n[{name}]  n={len(y):,}")
    print(f"  MAE  model={mae_m:.3f}  naive={mae_n:.3f}  improvement={100*(mae_n-mae_m)/mae_n:.1f}%")
    print(f"  R^2  model={r2_m:.3f}  naive={r2_n:.3f}")
    print(f"  Escalation(>=+5pt) events={esc.sum()}  AUROC(pred rise)={auc:.3f}")
    return dict(name=name, n=int(len(y)), mae_model=float(mae_m), mae_naive=float(mae_n),
                mae_improve_pct=float(100*(mae_n-mae_m)/mae_n), r2_model=float(r2_m),
                r2_naive=float(r2_n), escalation_events=int(esc.sum()),
                escalation_auroc=float(auc) if not np.isnan(auc) else None)

metrics = [evaluate("VALID 2022", Xva, yva, valid), evaluate("TEST 2023-24", Xte, yte, test)]
joblib.dump({"model":model,"X_cols":X_cols,"num_features":num_features,
             "cat_features":cat_features}, os.path.join(MOD,"lgbm_forecaster.joblib"))
json.dump(metrics, open(os.path.join(OUT,"model_metrics.json"),"w"), indent=2)
# feature importance
imp = pd.DataFrame({"feature":X_cols,"gain":model.booster_.feature_importance("gain")}).sort_values("gain",ascending=False)
imp.to_parquet(os.path.join(OUT,"feature_importance.parquet"), index=False)
print("\nTop 15 features by gain:")
print(imp.head(15).to_string(index=False))
print("\nStep 06 complete.")
