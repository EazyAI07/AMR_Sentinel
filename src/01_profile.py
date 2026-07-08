"""
AMR Sentinel — Step 01: Full dataset profiling.
Understand schema, coverage, missingness, and MIC value formats before any modeling.
"""
import pandas as pd
import numpy as np
import json

SRC = "/mnt/user-data/uploads/atlas_vivli_2004_2024.csv"

# Read a manageable sample first to lock column semantics, then stream full for coverage.
df0 = pd.read_csv(SRC, nrows=5000, low_memory=False)
cols = list(df0.columns)

META = ["Isolate Id", "Study", "Species", "Country", "State", "Gender",
        "Age Group", "Speciality", "Source", "Year"]

# Interpretation columns end with _I; their paired MIC column is the same name without _I.
interp_cols = [c for c in cols if c.endswith("_I")]
mic_cols = [c[:-2] for c in interp_cols if c[:-2] in cols]
# Gene columns = everything not meta, not MIC, not interp
gene_cols = [c for c in cols if c not in META and c not in interp_cols and c not in mic_cols]

print("Total columns:", len(cols))
print("Meta columns:", len(META))
print("Antibiotics (MIC/interp pairs):", len(mic_cols))
print("Gene/beta-lactamase columns:", len(gene_cols))
print("\nAntibiotics:", mic_cols)
print("\nGene columns:", gene_cols)

# Save column taxonomy
taxonomy = {"meta": META, "antibiotics": mic_cols,
            "interp_cols": interp_cols, "gene_cols": gene_cols}
with open("/home/claude/amr_sentinel/outputs/column_taxonomy.json", "w") as f:
    json.dump(taxonomy, f, indent=2)

# Now stream the full file in chunks to get coverage without blowing memory.
usecols = META + interp_cols + mic_cols
year_counts = {}
country_counts = {}
species_counts = {}
study_counts = {}
interp_value_counts = {}
mic_sample_values = {}
n_rows = 0

dtype_map = {c: "str" for c in cols}
reader = pd.read_csv(SRC, chunksize=100000, low_memory=False, dtype=dtype_map)
for chunk in reader:
    n_rows += len(chunk)
    year_counts_ch = chunk["Year"].value_counts()
    for k, v in year_counts_ch.items():
        year_counts[k] = year_counts.get(k, 0) + int(v)
    for k, v in chunk["Country"].value_counts().items():
        country_counts[k] = country_counts.get(k, 0) + int(v)
    for k, v in chunk["Species"].value_counts().items():
        species_counts[k] = species_counts.get(k, 0) + int(v)
    for k, v in chunk["Study"].value_counts().items():
        study_counts[k] = study_counts.get(k, 0) + int(v)
    # interpretation value vocab
    for ic in interp_cols:
        vc = chunk[ic].value_counts()
        d = interp_value_counts.setdefault(ic, {})
        for k, v in vc.items():
            d[k] = d.get(k, 0) + int(v)
    # sample distinct MIC string formats
    for mc in mic_cols:
        s = mic_sample_values.setdefault(mc, set())
        if len(s) < 60:
            s.update(chunk[mc].dropna().unique()[:60])

print("\nTOTAL ROWS:", n_rows)

# Coverage report
cov = {
    "n_rows": n_rows,
    "years": {str(k): year_counts[k] for k in sorted(year_counts, key=lambda x: str(x))},
    "n_countries": len(country_counts),
    "top_countries": dict(sorted(country_counts.items(), key=lambda x: -x[1])[:30]),
    "n_species": len(species_counts),
    "top_species": dict(sorted(species_counts.items(), key=lambda x: -x[1])[:30]),
    "studies": study_counts,
}
with open("/home/claude/amr_sentinel/outputs/coverage.json", "w") as f:
    json.dump(cov, f, indent=2, default=str)

# Interpretation vocabulary (collapse across all antibiotics)
global_interp = {}
for ic, d in interp_value_counts.items():
    for k, v in d.items():
        global_interp[k] = global_interp.get(k, 0) + v
print("\nGlobal interpretation vocabulary:")
for k, v in sorted(global_interp.items(), key=lambda x: -x[1]):
    print(f"  {repr(k)}: {v:,}")

with open("/home/claude/amr_sentinel/outputs/interp_vocab.json", "w") as f:
    json.dump({k: v for k, v in sorted(global_interp.items(), key=lambda x: -x[1])}, f, indent=2, default=str)

# MIC value formats (sample)
mic_formats = {mc: sorted(list(s))[:40] for mc, s in mic_sample_values.items()}
with open("/home/claude/amr_sentinel/outputs/mic_formats.json", "w") as f:
    json.dump(mic_formats, f, indent=2, default=str)

print("\nSample MIC formats (Meropenem):", mic_formats.get("Meropenem"))
print("Sample MIC formats (Ciprofloxacin):", mic_formats.get("Ciprofloxacin"))
print("\nProfiling complete.")
