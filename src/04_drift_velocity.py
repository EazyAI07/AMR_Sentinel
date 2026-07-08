"""
AMR Sentinel — Step 04: Resistance drift + velocity.

Drift (distributional early-warning):
  - Wasserstein-1 distance between baseline-window and recent-window log2-MIC distributions.
  - Signed mean shift (recent - baseline) in log2 dilutions -> direction of drift.
  - Year-over-year Wasserstein series (instability).
Velocity (trend):
  - Sen's slope + Mann-Kendall trend test on annual %R (robust, non-parametric).
  - OLS slope of mean log2-MIC per year (MIC drift velocity, dilutions/decade).
Computed at global (species x antibiotic) level with sufficiency filters.
"""
import pandas as pd, numpy as np, os
from scipy.stats import wasserstein_distance, norm

OUT = "/home/claude/amr_sentinel/data"
pg = pd.read_parquet(os.path.join(OUT, "panel_global.parquet"))
hist = pd.read_parquet(os.path.join(OUT, "mic_hist_global.parquet"))

MIN_YEARS = 6
MIN_N_PER_YEAR = 40
BASE_WIN = 3   # first N years
REC_WIN = 3    # last N years

def sens_slope(years, vals):
    years = np.asarray(years, float); vals = np.asarray(vals, float)
    slopes = []
    for i in range(len(years)):
        for j in range(i+1, len(years)):
            if years[j] != years[i]:
                slopes.append((vals[j]-vals[i])/(years[j]-years[i]))
    return np.median(slopes) if slopes else np.nan

def mann_kendall_p(vals):
    x = np.asarray(vals, float); n = len(x)
    if n < 4: return np.nan, np.nan
    s = 0
    for k in range(n-1):
        s += np.sign(x[k+1:] - x[k]).sum()
    # variance (no ties correction, adequate for continuous %R)
    var_s = n*(n-1)*(2*n+5)/18.0
    if s > 0:  z = (s-1)/np.sqrt(var_s)
    elif s < 0: z = (s+1)/np.sqrt(var_s)
    else: z = 0.0
    p = 2*(1-norm.cdf(abs(z)))
    return z, p

rows = []
groups = pg.groupby(["species", "antibiotic"], observed=True)
for (sp, ab), g in groups:
    g = g.sort_values("year")
    g = g[g["n"] >= MIN_N_PER_YEAR]
    if g["year"].nunique() < MIN_YEARS:
        continue
    years = g["year"].values
    pctR = g["pct_R"].values
    micm = g["mic_mean"].values
    total_n = int(g["n"].sum())

    # velocity
    slope_R = sens_slope(years, pctR)          # %R per year
    z_R, p_R = mann_kendall_p(pctR)
    # OLS slope of MIC mean
    A = np.polyfit(years, micm, 1)
    slope_mic = A[0]                            # log2 dilutions per year

    # drift: baseline vs recent Wasserstein on log2-MIC
    yrs_sorted = sorted(g["year"].unique())
    base_years = yrs_sorted[:BASE_WIN]
    rec_years = yrs_sorted[-REC_WIN:]
    hsub = hist[(hist.species==sp)&(hist.antibiotic==ab)]
    hb = hsub[hsub.year.isin(base_years)].groupby("mic_bin")["count"].sum()
    hr = hsub[hsub.year.isin(rec_years)].groupby("mic_bin")["count"].sum()
    if len(hb)==0 or len(hr)==0 or hb.sum()<50 or hr.sum()<50:
        continue
    w_dist = wasserstein_distance(hb.index.values, hr.index.values,
                                  hb.values.astype(float), hr.values.astype(float))
    base_mean = np.average(hb.index.values, weights=hb.values)
    rec_mean = np.average(hr.index.values, weights=hr.values)
    signed_shift = rec_mean - base_mean        # + = drift toward resistance

    # year-over-year Wasserstein instability
    yoy = []
    for y0, y1 in zip(yrs_sorted[:-1], yrs_sorted[1:]):
        a = hsub[hsub.year==y0].groupby("mic_bin")["count"].sum()
        b = hsub[hsub.year==y1].groupby("mic_bin")["count"].sum()
        if a.sum()>=30 and b.sum()>=30:
            yoy.append(wasserstein_distance(a.index.values,b.index.values,
                                            a.values.astype(float),b.values.astype(float)))
    yoy_mean = float(np.mean(yoy)) if yoy else np.nan

    rows.append(dict(species=sp, antibiotic=ab, n_total=total_n,
                     n_years=g["year"].nunique(),
                     year_start=int(yrs_sorted[0]), year_end=int(yrs_sorted[-1]),
                     pctR_start=float(pctR[0]), pctR_end=float(pctR[-1]),
                     velocity_R=slope_R, mk_z=z_R, mk_p=p_R,
                     velocity_mic=slope_mic,
                     wasserstein_drift=w_dist, signed_mic_shift=signed_shift,
                     yoy_instability=yoy_mean))

drift = pd.DataFrame(rows)
# directional drift score: reward rightward MIC shift + distributional movement
drift["drift_toward_R"] = (drift["signed_mic_shift"] > 0).astype(int)
drift.to_parquet(os.path.join(OUT, "drift_global.parquet"), index=False)
print("drift_global rows:", len(drift))
print("\nTop 15 by Wasserstein drift (rightward only, n>=2000):")
top = drift[(drift.signed_mic_shift>0)&(drift.n_total>=2000)].sort_values("wasserstein_drift", ascending=False).head(15)
print(top[["species","antibiotic","n_total","pctR_start","pctR_end","velocity_R","velocity_mic","wasserstein_drift","signed_mic_shift"]].to_string(index=False))
print("Step 04 complete.")
