"""AMR Sentinel — Step 09: publication figures."""
import pandas as pd, numpy as np, os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
plt.rcParams.update({"figure.dpi":130,"font.size":10,"axes.grid":True,"grid.alpha":0.25,"axes.spines.top":False,"axes.spines.right":False})
OUT="/home/claude/amr_sentinel/data"; FIG="/home/claude/amr_sentinel/figures"
NAVY="#1f3a5f"; RUST="#b5651d"; TEAL="#2a7f7f"; GOLD="#c9a227"

cov=json.load(open("/home/claude/amr_sentinel/outputs/coverage.json"))
pg=pd.read_parquet(f"{OUT}/panel_global.parquet")
hist=pd.read_parquet(f"{OUT}/mic_hist_global.parquet")
drift=pd.read_parquet(f"{OUT}/drift_global.parquet")

# Fig 1: coverage
fig,ax=plt.subplots(1,3,figsize=(15,4.2))
yrs={int(k):v for k,v in cov["years"].items()}
ax[0].bar(list(yrs.keys()),list(yrs.values()),color=NAVY); ax[0].set_title("Isolates per year"); ax[0].set_xlabel("Year")
tc=cov["top_countries"]; items=list(tc.items())[:12][::-1]
ax[1].barh([k for k,_ in items],[v for _,v in items],color=TEAL); ax[1].set_title("Top 12 countries")
ts=cov["top_species"]; items=list(ts.items())[:12][::-1]
ax[2].barh([k for k,_ in items],[v for _,v in items],color=RUST); ax[2].set_title("Top 12 pathogens")
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_coverage.png",bbox_inches="tight"); plt.close()

# Fig 2: resistance trends for flagship combos
combos=[("Klebsiella pneumoniae","Meropenem"),("Escherichia coli","Levofloxacin"),
        ("Acinetobacter baumannii","Meropenem"),("Klebsiella pneumoniae","Cefepime"),
        ("Escherichia coli","Ceftazidime avibactam"),("Staphylococcus aureus","Ceftaroline")]
fig,axes=plt.subplots(2,3,figsize=(15,8))
for a,(sp,ab) in zip(axes.ravel(),combos):
    s=pg[(pg.species==sp)&(pg.antibiotic==ab)&(pg.n>=40)].sort_values("year")
    if len(s)<3: a.set_title(f"{sp}\n{ab} (sparse)"); continue
    a2=a.twinx()
    a.plot(s.year,s.pct_R,"o-",color=RUST,label="%R"); a.set_ylabel("%R",color=RUST)
    a2.plot(s.year,s.mic_mean,"s--",color=NAVY,alpha=0.7,label="mean log2 MIC"); a2.set_ylabel("mean log2 MIC",color=NAVY)
    a.set_title(f"{sp}\n{ab}",fontsize=10); a.grid(alpha=0.2)
plt.suptitle("Resistance (%R) and MIC drift (mean log2 MIC), 2004-2024",y=1.01,fontsize=13)
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_trends.png",bbox_inches="tight"); plt.close()

# Fig 3: MIC distribution drift overlay
fig,axes=plt.subplots(1,3,figsize=(15,4.2))
def plot_drift(a,sp,ab,y0set,y1set,lbl0,lbl1):
    h=hist[(hist.species==sp)&(hist.antibiotic==ab)]
    hb=h[h.year.isin(y0set)].groupby("mic_bin")["count"].sum()
    hr=h[h.year.isin(y1set)].groupby("mic_bin")["count"].sum()
    bins=sorted(set(hb.index)|set(hr.index))
    b=[hb.get(x,0) for x in bins]; r=[hr.get(x,0) for x in bins]
    b=np.array(b)/max(sum(b),1); r=np.array(r)/max(sum(r),1)
    w=0.4
    a.bar([x-w/2 for x in bins],b,width=w,color=NAVY,alpha=0.8,label=lbl0)
    a.bar([x+w/2 for x in bins],r,width=w,color=RUST,alpha=0.8,label=lbl1)
    wd=wasserstein_distance(hb.index.values,hr.index.values,hb.values.astype(float),hr.values.astype(float))
    a.set_title(f"{sp}\n{ab}  (W={wd:.2f})",fontsize=10); a.set_xlabel("log2 MIC"); a.legend(fontsize=8)
plot_drift(axes[0],"Klebsiella pneumoniae","Meropenem",[2010,2011,2012],[2022,2023,2024],"2010-12","2022-24")
plot_drift(axes[1],"Escherichia coli","Levofloxacin",[2010,2011,2012],[2022,2023,2024],"2010-12","2022-24")
plot_drift(axes[2],"Klebsiella pneumoniae","Cefepime",[2010,2011,2012],[2022,2023,2024],"2010-12","2022-24")
plt.suptitle("Resistance drift: log2-MIC distribution shift (baseline vs recent)",y=1.02,fontsize=13)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_mic_drift.png",bbox_inches="tight"); plt.close()

# Fig 4: drift landscape
d=drift[(drift.n_total>=1000)].copy()
fig,ax=plt.subplots(figsize=(9,6.5))
sc=ax.scatter(d.velocity_mic,d.velocity_R,s=np.sqrt(d.n_total),c=d.wasserstein_drift,cmap="YlOrRd",alpha=0.75,edgecolor="k",linewidth=0.3)
ax.axhline(0,color="gray",lw=0.7); ax.axvline(0,color="gray",lw=0.7)
ax.set_xlabel("MIC drift velocity (log2 dilutions / year)"); ax.set_ylabel("Resistance velocity (%R / year, Sen's slope)")
plt.colorbar(sc,label="Wasserstein drift (baseline->recent)")
# label a few extreme points
for _,r in d.sort_values("wasserstein_drift",ascending=False).head(8).iterrows():
    ax.annotate(f"{r.species.split()[0][:4]}. {r.antibiotic[:10]}",(r.velocity_mic,r.velocity_R),fontsize=7)
ax.set_title("AMR Sentinel drift landscape (bubble = #isolates)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_drift_landscape.png",bbox_inches="tight"); plt.close()

# Fig 5: forecast calibration
import joblib
b=joblib.load("/home/claude/amr_sentinel/models/lgbm_forecaster.joblib"); model=b["model"]; X_cols=b["X_cols"]; catf=b["cat_features"]
feat=pd.read_parquet(f"{OUT}/forecast_features.parquet")
for c in catf: feat[c]=feat[c].astype("category")
feat["n_lag1_log"]=np.log1p(feat["n_lag1"])
test=feat[feat.year.isin([2023,2024])].copy()
test["pred"]=np.clip(model.predict(test[X_cols]),0,100)
fig,axes=plt.subplots(1,2,figsize=(13,5))
axes[0].scatter(test.target_pctR,test.pred,s=6,alpha=0.25,color=NAVY)
axes[0].plot([0,100],[0,100],"r--"); axes[0].set_xlabel("Actual %R (2023-24)"); axes[0].set_ylabel("Predicted %R"); axes[0].set_title("Forecast calibration (held-out)")
m=json.load(open(f"{OUT}/model_metrics.json"))[1]
axes[1].bar(["Model","Naive persistence"],[m["mae_model"],m["mae_naive"]],color=[RUST,"#999"])
axes[1].set_ylabel("MAE (percentage points)"); axes[1].set_title(f"Test MAE — {m['mae_improve_pct']:.1f}% better than persistence")
for i,v in enumerate([m["mae_model"],m["mae_naive"]]): axes[1].text(i,v+0.03,f"{v:.2f}",ha="center")
plt.tight_layout(); plt.savefig(f"{FIG}/fig5_forecast.png",bbox_inches="tight"); plt.close()

# Fig 6: emergence heatmap (pathogen x drug class)
rs=pd.read_parquet(f"{OUT}/risk_scores.parquet")
rs2=rs[rs.n_2024>=40]
top_sp=rs2.groupby("species")["sentinel_score"].mean().sort_values(ascending=False).head(12).index
piv=rs2[rs2.species.isin(top_sp)].pivot_table(index="species",columns="drug_class",values="emergence_score",aggfunc="mean")
fig,ax=plt.subplots(figsize=(12,6))
im=ax.imshow(piv.values,cmap="YlOrRd",aspect="auto",vmin=0,vmax=100)
ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns,rotation=45,ha="right")
ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
plt.colorbar(im,label="Mean emergence score"); ax.set_title("Emergence-score heatmap: pathogen x drug class (2025 forecast)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig6_emergence_heatmap.png",bbox_inches="tight"); plt.close()

print("Figures written:", sorted(os.listdir(FIG)))
