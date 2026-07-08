"""
AMR Sentinel — Step 02: Clean, parse MIC to log2 dilution scale, build long table + panel.

Design notes (documented for the manuscript):
- MIC values are on a doubling-dilution scale -> natural transform is log2(MIC mg/L).
- Censored values:
    '<=x' / '<x'  (left-censored, fully susceptible tail): placed at log2(x).
    '>x'          (right-censored, the emerging-resistance tail): placed at log2(x)+1
                  (one dilution above the highest tested concentration), because that is
                  precisely where nascent resistance accumulates and we do not want to
                  compress the signal we are trying to detect.
    '>=x'         : placed at log2(x).
- Interpretation harmonized to S / I / R (already clean in source).
- Output 1: long_susceptibility.parquet  (isolate x antibiotic, non-null MIC only)
- Output 2: gene_markers.parquet          (isolate-level gene presence)
- Panel is built in step 03 from the long table.
"""
import pandas as pd
import numpy as np
import json, os, math
import pyarrow as pa
import pyarrow.parquet as pq

SRC = "/mnt/user-data/uploads/atlas_vivli_2004_2024.csv"
OUT = "/home/claude/amr_sentinel/data"
tax = json.load(open("/home/claude/amr_sentinel/outputs/column_taxonomy.json"))
META = tax["meta"]; ABX = tax["antibiotics"]; GENES = tax["gene_cols"]

def parse_mic_series(s: pd.Series) -> pd.DataFrame:
    """Vectorized parse of a raw MIC string series -> (log2mic, censor code)."""
    x = s.astype("string").str.strip()
    censor = pd.Series(pd.NA, index=s.index, dtype="string")
    num = pd.Series(np.nan, index=s.index, dtype="float64")

    left_eq = x.str.startswith("<=", na=False)
    left    = x.str.startswith("<", na=False) & ~left_eq
    right_eq = x.str.startswith(">=", na=False)
    right   = x.str.startswith(">", na=False) & ~right_eq
    plain = x.notna() & ~left_eq & ~left & ~right_eq & ~right

    def to_num(mask, strip_chars):
        vals = x[mask].str.replace(strip_chars, "", regex=True)
        return pd.to_numeric(vals, errors="coerce")

    num.loc[left_eq] = to_num(left_eq, r"^<=")
    num.loc[left]    = to_num(left, r"^<")
    num.loc[right_eq]= to_num(right_eq, r"^>=")
    num.loc[right]   = to_num(right, r"^>")
    num.loc[plain]   = pd.to_numeric(x[plain], errors="coerce")

    censor.loc[left_eq | left] = "left"
    censor.loc[right_eq] = "right_eq"
    censor.loc[right] = "right"
    censor.loc[plain] = "none"

    log2 = np.log2(num.where(num > 0))
    # push right-censored (open-ended high) one dilution up
    log2 = log2 + (censor == "right").astype(float) * 1.0
    return pd.DataFrame({"mic_log2": log2, "censor": censor})

# ---- Stream, melt per chunk, write long parquet incrementally ----
long_path = os.path.join(OUT, "long_susceptibility.parquet")
gene_path = os.path.join(OUT, "gene_markers.parquet")
if os.path.exists(long_path): os.remove(long_path)

dtype_map = {c: "str" for c in (META + ABX + [a+"_I" for a in ABX] + GENES)}
writer = None
gene_frames = []
n_long = 0
chunk_idx = 0

reader = pd.read_csv(SRC, chunksize=100000, low_memory=False, dtype=dtype_map)
for chunk in reader:
    chunk_idx += 1
    chunk["Year"] = pd.to_numeric(chunk["Year"], errors="coerce").astype("Int64")
    base = chunk[["Isolate Id", "Study", "Species", "Country", "Year", "Source", "Age Group", "Gender"]].copy()
    base.columns = ["isolate_id", "study", "species", "country", "year", "source", "age_group", "gender"]

    pieces = []
    for ab in ABX:
        mic_raw = chunk[ab]
        interp = chunk[ab + "_I"]
        both_null = mic_raw.isna() & interp.isna()
        if both_null.all():
            continue
        parsed = parse_mic_series(mic_raw)
        piece = base.copy()
        piece["antibiotic"] = ab
        piece["mic_log2"] = parsed["mic_log2"].values
        piece["censor"] = parsed["censor"].values
        piece["interp"] = interp.values
        keep = ~(mic_raw.isna() & interp.isna())
        piece = piece[keep.values]
        pieces.append(piece)
    long_chunk = pd.concat(pieces, ignore_index=True)
    # harmonize interp
    long_chunk["interp"] = long_chunk["interp"].str.strip()
    long_chunk = long_chunk[long_chunk["interp"].isin(["Susceptible", "Intermediate", "Resistant"]) | long_chunk["mic_log2"].notna()]
    long_chunk["R"] = (long_chunk["interp"] == "Resistant").astype("Int8")
    long_chunk["NS"] = long_chunk["interp"].isin(["Resistant", "Intermediate"]).astype("Int8")  # non-susceptible

    table = pa.Table.from_pandas(long_chunk, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(long_path, table.schema)
    writer.write_table(table)
    n_long += len(long_chunk)

    # gene markers (presence). Values are gene family strings or NA.
    g = chunk[["Isolate Id"] + GENES].copy()
    g.columns = ["isolate_id"] + GENES
    gene_frames.append(g)

    if chunk_idx % 3 == 0:
        print(f"  processed {chunk_idx} chunks, long rows so far: {n_long:,}")

if writer: writer.close()
print("Long table rows:", f"{n_long:,}")

genes_all = pd.concat(gene_frames, ignore_index=True)
# Convert gene columns to presence flags (non-null & not obviously negative)
for gcol in GENES:
    genes_all[gcol] = genes_all[gcol].notna().astype("Int8")
genes_all.to_parquet(gene_path, index=False)
print("Gene marker rows:", f"{len(genes_all):,}")
print("Gene positivity (top):")
print(genes_all[GENES].mean().sort_values(ascending=False).head(10))

print("\nStep 02 complete.")
