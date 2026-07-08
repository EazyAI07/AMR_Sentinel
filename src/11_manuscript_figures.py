"""Regenerate manuscript figures from the authoritative dashboard payload so
every number in the paper matches the shipped dashboard exactly."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
plt.rcParams.update({"font.size":11,"axes.spesine" if False else "axes.grid":True,
                     "grid.alpha":0.25,"axes.edgecolor":"#444","figure.dpi":150})
INK="#0d1320"; TEAL="#2fb6a3"; AMBER="#e6a94d"; RED="#e5484d"; SLATE="#5b6b82"
J=json.load(open("data/dashboard_data.json"))
m=J["metrics"]; risk=J["risk"]; caz=J["cazavi"]; pth=J["pathogen_risk"]; cty=J["country_risk"]
OUT="manuscript"
import os; os.makedirs(OUT,exist_ok=True)

# FIG 1 — Forecast validation: model vs baselines (MAE, proportion scale ->pp)
fig,ax=plt.subplots(figsize=(6.2,3.8))
labels=["LightGBM\n(this work)","Persistence\nbaseline","Linear-trend\nbaseline"]
vals=[m["test_mae"]*100, m["persist_mae"]*100, m["trend_mae"]*100]
cols=[TEAL,SLATE,SLATE]
b=ax.bar(labels,vals,color=cols,width=0.6,edgecolor="#222")
for r,v in zip(b,vals): ax.text(r.get_x()+r.get_width()/2,v+0.05,f"{v:.2f}",ha="center",va="bottom",fontweight="bold")
ax.set_ylabel("Test MAE (percentage points of %NS)")
ax.set_title(f"Next-year forecast accuracy on held-out 2023-2024  (R\u00b2={m['test_r2']:.3f})",fontsize=11)
ax.set_ylim(0,max(vals)*1.2)
fig.tight_layout(); fig.savefig(f"{OUT}/figA_forecast_validation.png",bbox_inches="tight"); plt.close()

# FIG 2 — SHAP importance
import csv
feats=[]; imp=[]; nice=[]
for row in csv.DictReader(open("data/shap_importance.csv")):
    feats.append(row["feature"]); imp.append(float(row["mean_abs_shap"])); nice.append(row["nice"])
order=np.argsort(imp)[::-1][:12][::-1]
fig,ax=plt.subplots(figsize=(6.4,4.2))
yv=[nice[i] for i in order]; xv=[imp[i] for i in order]
cols=[TEAL if xv[k]==max(xv) else (AMBER if xv[k]>0.01 else SLATE) for k in range(len(xv))]
ax.barh(range(len(xv)),xv,color=cols,edgecolor="#222")
ax.set_yticks(range(len(xv))); ax.set_yticklabels(yv,fontsize=9)
ax.set_xlabel("mean |SHAP value|  (impact on predicted %NS, proportion)")
ax.set_title("Feature attribution of the forecasting model",fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/figB_shap.png",bbox_inches="tight"); plt.close()

# FIG 3 — Drift/early-warning landscape: predicted %NS vs velocity, colored by EWRS, sized by n
fig,ax=plt.subplots(figsize=(6.8,4.6))
x=np.array([r["pNS"] for r in risk]); y=np.array([r.get("vel") or 0 for r in risk])
ew=np.array([r["ewrs"] for r in risk]); n=np.array([r["n"] for r in risk])
sc=ax.scatter(x,y,c=ew,s=np.clip(n/6,6,120),cmap="RdYlGn_r",alpha=0.7,edgecolor="none",vmin=40,vmax=70)
ax.axhspan(0,y.max()*1.05,xmin=0,xmax=0.18,color=RED,alpha=0.06)
ax.axhline(0,color="#888",lw=0.8,ls="--")
ax.set_xlabel("current non-susceptibility (%NS, 2024)")
ax.set_ylabel("resistance velocity (pp / year)")
ax.set_title("Early-warning landscape: low burden + positive velocity = emerging quadrant (left, shaded)",fontsize=10)
cb=fig.colorbar(sc,ax=ax); cb.set_label("Early-Warning Risk Score")
fig.tight_layout(); fig.savefig(f"{OUT}/figC_landscape.png",bbox_inches="tight"); plt.close()

# FIG 4 — Pathogen ranking (mean EWRS)
pth_s=sorted(pth,key=lambda d:d["ewrs"] if "ewrs" in d else d.get("mean_ewrs",0))
key_e="ewrs" if "ewrs" in pth[0] else ("mean_ewrs" if "mean_ewrs" in pth[0] else list(pth[0].keys())[1])
names=[p.get("sp") or p.get("species") for p in pth_s]; ev=[p[key_e] for p in pth_s]
fig,ax=plt.subplots(figsize=(6.4,5.2))
cols=[RED if v>=55 else (AMBER if v>=48 else TEAL) for v in ev]
ax.barh(range(len(ev)),ev,color=cols,edgecolor="#222")
ax.set_yticks(range(len(ev))); ax.set_yticklabels(names,fontsize=8.5,fontstyle="italic")
ax.set_xlabel("mean Early-Warning Risk Score"); ax.set_title("Pathogen-level risk ranking",fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/figD_pathogens.png",bbox_inches="tight"); plt.close()

# FIG 5 — CAZ-AVI flagship multi-country trajectories (cazavi = dict country -> {yr,pNS})
fig,ax=plt.subplots(figsize=(6.8,4.4))
items=[(co,s) for co,s in caz.items() if s.get("yr") and s.get("pNS") and len(s["yr"])>=4]
items=sorted(items,key=lambda kv:-max(kv[1]["pNS"]))[:10]
for co,s in items:
    ax.plot(s["yr"],s["pNS"],marker="o",ms=3,lw=1.3,label=co)
ax.set_xlabel("year"); ax.set_ylabel("% non-susceptible to ceftazidime-avibactam")
ax.set_title("Last-line agent watch: K. pneumoniae vs ceftazidime-avibactam",fontsize=10.5)
ax.legend(fontsize=7,ncol=2,loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/figE_cazavi.png",bbox_inches="tight"); plt.close()

print("figures written to manuscript/:")
import glob
for f in sorted(glob.glob(f"{OUT}/fig*.png")): print(" ",f, os.path.getsize(f))
print("metrics used:", {k:round(v,4) for k,v in m.items()})
