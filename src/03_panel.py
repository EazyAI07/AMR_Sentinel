"""AMR Sentinel — Step 03 (vectorized): Panel construction using named aggregations."""
import pandas as pd, numpy as np, os
OUT = "/home/claude/amr_sentinel/data"
cols = ["species", "antibiotic", "country", "year", "mic_log2", "R", "NS", "study"]
df = pd.read_parquet(os.path.join(OUT, "long_susceptibility.parquet"), columns=cols)
print("Loaded long rows:", f"{len(df):,}")
df = df.dropna(subset=["year"])
df["year"] = df["year"].astype(np.int16)
df["R"] = df["R"].astype("float32"); df["NS"] = df["NS"].astype("float32")
df["mic_log2"] = df["mic_log2"].astype("float32")

def build_panel(keys, name):
    g = df.groupby(keys, observed=True)
    out = g.agg(n=("R","size"), n_R=("R","sum"), n_NS=("NS","sum"),
                pct_R=("R","mean"), pct_NS=("NS","mean"),
                mic_mean=("mic_log2","mean"), mic_median=("mic_log2","median"),
                mic_std=("mic_log2","std"), n_studies=("study","nunique")).reset_index()
    p90 = g["mic_log2"].quantile(0.90).reset_index().rename(columns={"mic_log2":"mic_p90"})
    out = out.merge(p90, on=keys)
    out["pct_R"] *= 100.0; out["pct_NS"] *= 100.0
    out.to_parquet(os.path.join(OUT, f"{name}.parquet"), index=False)
    print(f"{name} rows: {len(out):,}")

print("Country panel..."); build_panel(["species","antibiotic","country","year"], "panel_country")
print("Global panel...");  build_panel(["species","antibiotic","year"], "panel_global")
print("MIC histograms...")
d2 = df.dropna(subset=["mic_log2"]).copy()
d2["mic_bin"] = np.round(d2["mic_log2"]).astype(np.int8)
d2.groupby(["species","antibiotic","year","mic_bin"], observed=True).size().reset_index(name="count").to_parquet(os.path.join(OUT,"mic_hist_global.parquet"), index=False)
d2.groupby(["species","antibiotic","country","year","mic_bin"], observed=True).size().reset_index(name="count").to_parquet(os.path.join(OUT,"mic_hist_country.parquet"), index=False)
print("Step 03 complete.")
