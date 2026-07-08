"""
AMR Sentinel — Step 05: Feature engineering for one-step-ahead forecasting.
Target: pct_R at year t for (species, antibiotic, country).
Features: information available up to year t-1 only (no leakage).
"""
import pandas as pd, numpy as np, os, json

OUT = "/home/claude/amr_sentinel/data"
SRC = "/mnt/user-data/uploads/atlas_vivli_2004_2024.csv"
tax = json.load(open("/home/claude/amr_sentinel/outputs/column_taxonomy.json"))
GENES = tax["gene_cols"]

# --- Gene prevalence per (species, country, year) ---
meta = pd.read_csv(SRC, usecols=["Isolate Id","Species","Country","Year"], low_memory=False)
meta.columns = ["isolate_id","species","country","year"]
meta["isolate_id"] = meta["isolate_id"].astype(str)
meta["year"] = pd.to_numeric(meta["year"], errors="coerce")
genes = pd.read_parquet(os.path.join(OUT, "gene_markers.parquet"))
genes["isolate_id"] = genes["isolate_id"].astype(str)
gm = meta.merge(genes, on="isolate_id", how="left").dropna(subset=["year"])
gm["year"] = gm["year"].astype(int)
key_gene_cols = ["NDM","KPC","OXA","VIM","IMP","CTX-M-1","CTX-M-9","SHV","TEM","CMY2","DHA","AMPC"]
key_gene_cols = [c for c in key_gene_cols if c in GENES]
gp = gm.groupby(["species","country","year"], observed=True)[key_gene_cols].mean().reset_index()
gp.columns = ["species","country","year"] + [f"gene_{c}" for c in key_gene_cols]
# carbapenemase composite
carb = gm.groupby(["species","country","year"], observed=True)[["NDM","KPC","OXA","VIM","IMP"]].mean().max(axis=1).reset_index(name="gene_carbapenemase_max")
gp = gp.merge(carb, on=["species","country","year"], how="left")
gp.to_parquet(os.path.join(OUT, "gene_pos_scy.parquet"), index=False)
print("gene_pos_scy rows:", len(gp))

# --- Build forecasting feature panel ---
pc = pd.read_parquet(os.path.join(OUT, "panel_country.parquet"))
pg = pd.read_parquet(os.path.join(OUT, "panel_global.parquet"))[["species","antibiotic","year","pct_R","mic_mean","n"]]
pg.columns = ["species","antibiotic","year","glob_pctR","glob_mic","glob_n"]

pc = pc.sort_values(["species","antibiotic","country","year"])
grp = ["species","antibiotic","country"]

# lags within each series
for lag in [1,2,3]:
    pc[f"pctR_lag{lag}"] = pc.groupby(grp, observed=True)["pct_R"].shift(lag)
    pc[f"mic_lag{lag}"]  = pc.groupby(grp, observed=True)["mic_mean"].shift(lag)
    pc[f"n_lag{lag}"]    = pc.groupby(grp, observed=True)["n"].shift(lag)
    pc[f"p90_lag{lag}"]  = pc.groupby(grp, observed=True)["mic_p90"].shift(lag)
    pc[f"pctNS_lag{lag}"]= pc.groupby(grp, observed=True)["pct_NS"].shift(lag)

# drift & momentum features from lagged values (t-1 relative to t-2, t-3)
pc["mic_drift_1"] = pc["mic_lag1"] - pc["mic_lag2"]
pc["mic_drift_2"] = pc["mic_lag2"] - pc["mic_lag3"]
pc["pctR_delta_1"] = pc["pctR_lag1"] - pc["pctR_lag2"]
pc["pctR_delta_2"] = pc["pctR_lag2"] - pc["pctR_lag3"]
# 3-yr trailing slope of %R (through t-1)
pc["pctR_slope3"] = (pc["pctR_lag1"] - pc["pctR_lag3"]) / 2.0
pc["year_prev"] = pc["year"] - 1

# merge global context AT t-1
pc = pc.merge(pg.rename(columns={"year":"year_prev"}), on=["species","antibiotic","year_prev"], how="left")
# merge gene prevalence AT t-1
gp2 = gp.rename(columns={"year":"year_prev"})
pc = pc.merge(gp2, on=["species","country","year_prev"], how="left")

# target = current-year pct_R; require label stability and feature availability
pc["target_pctR"] = pc["pct_R"]
pc["target_n"] = pc["n"]
feat = pc.dropna(subset=["pctR_lag1","mic_lag1","n_lag1"]).copy()
feat = feat[(feat["n_lag1"]>=30) & (feat["target_n"]>=20)]

# drug class / gram stain metadata
DRUG_CLASS = {
 'Amikacin':'Aminoglycoside','Gentamicin':'Aminoglycoside',
 'Amoxycillin clavulanate':'BL-BLI','Ampicillin sulbactam':'BL-BLI','Piperacillin tazobactam':'BL-BLI',
 'Ceftazidime avibactam':'BL-BLI','Ceftolozane tazobactam':'BL-BLI','Meropenem vaborbactam':'BL-BLI',
 'Aztreonam avibactam':'BL-BLI','Cefoperazone sulbactam':'BL-BLI','Sulbactam':'BL-BLI',
 'Ampicillin':'Penicillin','Penicillin':'Penicillin','Oxacillin':'Penicillin',
 'Cefepime':'Cephalosporin','Cefixime':'Cephalosporin','Cefoxitin':'Cephalosporin',
 'Cefpodoxime':'Cephalosporin','Ceftaroline':'Cephalosporin','Ceftazidime':'Cephalosporin',
 'Ceftibuten':'Cephalosporin','Ceftriaxone':'Cephalosporin','Cefiderocol':'Siderophore-Ceph',
 'Ciprofloxacin':'Fluoroquinolone','Levofloxacin':'Fluoroquinolone','Moxifloxacin':'Fluoroquinolone',
 'Gatifloxacin':'Fluoroquinolone',
 'Azithromycin':'Macrolide','Clarithromycin':'Macrolide','Erythromycin':'Macrolide',
 'Clindamycin':'Lincosamide','Doripenem':'Carbapenem','Ertapenem':'Carbapenem',
 'Imipenem':'Carbapenem','Meropenem':'Carbapenem','Aztreonam':'Monobactam',
 'Colistin':'Polymyxin','Daptomycin':'Lipopeptide','Linezolid':'Oxazolidinone',
 'Metronidazole':'Nitroimidazole','Minocycline':'Tetracycline','Tetracycline':'Tetracycline',
 'Tigecycline':'Glycylcycline','Vancomycin':'Glycopeptide','Teicoplanin':'Glycopeptide',
 'Quinupristin dalfopristin':'Streptogramin','Trimethoprim sulfa':'Folate-inhibitor',
}
feat["drug_class"] = feat["antibiotic"].map(DRUG_CLASS).fillna("Other")
GRAM_NEG = {'Escherichia coli','Klebsiella pneumoniae','Pseudomonas aeruginosa','Acinetobacter baumannii',
            'Enterobacter cloacae','Klebsiella oxytoca','Klebsiella aerogenes','Serratia marcescens',
            'Proteus mirabilis','Citrobacter freundii','Citrobacter koseri','Haemophilus influenzae',
            'Enterobacter asburiae','Proteus vulgaris','Moraxella catarrhalis','Acinetobacter lwoffii'}
feat["gram"] = np.where(feat["species"].isin(GRAM_NEG), "neg",
                np.where(feat["species"].str.startswith(("Staph","Strep","Entero")), "pos", "other"))

feat.to_parquet(os.path.join(OUT, "forecast_features.parquet"), index=False)
print("forecast_features rows:", len(feat))
print("target years:", sorted(feat["year"].unique()))
print("year distribution:")
print(feat["year"].value_counts().sort_index().to_string())
print("Step 05 complete.")
