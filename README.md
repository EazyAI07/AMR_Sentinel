# AMR Sentinel

**An explainable machine-learning system for early detection of emerging antimicrobial resistance.**

AMR Sentinel looks one step earlier than conventional surveillance. Instead of waiting for isolates to cross a clinical breakpoint, it tracks the *drift* of the whole MIC distribution toward higher concentrations, measures how fast that drift is moving, and forecasts next-year non-susceptibility with a gradient-boosted model. The signals are blended into a 0–100 Early-Warning Risk Score and surfaced through a self-contained interactive dashboard.

Built on the Pfizer ATLAS register (via Vivli): **1,011,168 isolates, 2004–2024, 83 countries, 47 antibiotics.**

## What's in this repository

```
amr_sentinel/
├── src/                         analytical pipeline (run in order)
│   ├── mic_utils.py             MIC → log2 parsing with interval-censoring
│   ├── 01_profile.py            schema / coverage profiling
│   ├── 02_clean_transform.py    streaming clean + long-format susceptibility
│   ├── 03_panel.py              (species × antibiotic × country × year) panel
│   ├── 04_drift_velocity.py     resistance drift, velocity, signed Wasserstein,
│   │                            Mann-Kendall, on each combo's COMMON support
│   ├── 05_features.py           next-year forecast feature matrix (lags, drift,
│   │                            gene carriage, taxonomic/regional context)
│   ├── 06_forecast_model.py     LightGBM forecaster, strict temporal split
│   ├── 07_shap.py               SHAP TreeExplainer attribution
│   ├── 08_risk_forecast.py      Early-Warning Risk Score (EWRS) 0–100
│   ├── 09_figures.py            manuscript / analysis figures
│   ├── 10_export_dashboard.py   compact JSON payload for the dashboard
│   ├── 11_manuscript_figures.py paper figures from the dashboard payload
│   └── 12_build_manuscript.js   assembles the Word manuscript (docx-js)
├── data/                        model, metrics, SHAP, risk summaries, payload
├── figures/                     rendered figures (PNG)
├── manuscript/                  paper figures
├── index.html                   interactive dashboard
├── AMR_Sentinel_Manuscript.docx
├── requirements.txt
├── vercel.json                   
├── .nojekyll                    
└── README.md
```

---

## Method in brief

**Unit of analysis.** Every `(species × antibiotic × country × year)` cell, aggregating the MIC distribution and the resistance / non-susceptibility rate.

**Resistance drift.** MIC values are a doubling-dilution series, so each is mapped to a log2 index (censored values placed one dilution beyond the reported boundary). Drift is measured three ways:
- **velocity**, the slope of mean log2-MIC (dilutions/yr) and of the resistance rate (percentage points/yr);
- **MIC50 / MIC90** trajectory;
- **signed Wasserstein distance** between early and recent MIC distributions (positive = rightward, toward resistance).

**Common-support correction (important).** Test panels change between years, so a naive distribution comparison confounds real drift with a shifting measurement grid. Every distribution metric is computed on the **dilution range common** to the years being compared. Skipping this inflates drift; it is a prerequisite, not an option.

**Forecasting.** A pooled **LightGBM** regressor predicts year *t+1* non-susceptibility from lagged resistance, drift/velocity, global (pooled) drift for the same drug–bug pair, volume, gene carriage, and taxonomic / drug-class / regional context. A strict temporal split (train ≤2021, validate 2022, test 2023–24) prevents leakage. Pooling lets a drift signature seen in one country inform the same pair elsewhere, something single-series models cannot do.

**Explainability.** SHAP (tree explainer) shows the model is anchored by current and recent non-susceptibility, with drift/velocity adding smaller, consistent lift, which is exactly where the early-warning value lies for still-susceptible cells.

**Early-Warning Risk Score.** A 0–100 percentile blend of trajectory, velocity, Wasserstein drift, and forecast increase, kept sensitive to low-resistance cells.

---

## Headline results

| Metric (held-out 2023–2024) | Value |
|---|---|
| Forecast MAE | **4.07 pp** of non-susceptibility |
| Forecast R² | **0.955** |
| Improvement vs. persistence | **10.3%** |
| 80% prediction-interval coverage | 73.3% (mildly optimistic) |

- Highest-risk pathogens: **A. baumannii** and **K. pneumoniae** (WHO critical-priority carbapenem-resistant organisms), a face-validity check on the scoring.
- Flagship early-warning signal: rising non-susceptibility to **ceftazidime-avibactam in K. pneumoniae**, a last-line agent, in several countries where resistance is still in single or low double digits.

---

## Reproducing the analysis

The ATLAS data are not redistributed here; approved researchers obtain them through the [Vivli AMR platform](https://amr.vivli.org). Place the CSV at `data/atlas_vivli_2004_2024.csv`, then:

```bash
pip install -r requirements.txt         
python src/01_profile.py
python src/02_clean_transform.py
python src/03_panel.py
python src/04_drift_velocity.py
python src/05_features.py
python src/06_forecast_model.py
python src/07_shap.py
python src/08_risk_forecast.py
python src/09_figures.py
python src/10_export_dashboard.py
python src/11_manuscript_figures.py
```

Numbers can vary slightly with the minimum-cell threshold and species set; those are the two parameters that most affect which cells enter the panel.

---

## The dashboard

`index.html` is a single self-contained file. Plotly and the world topology are inlined, so it runs equally well offline — just double-click and open it in any modern browser — or hosted online with no server and no build step.

---

## Important caveats

- ATLAS is a **sentinel / convenience network**, not a population-representative sample; reported levels are not national prevalence, and cross-country comparisons carry sampling differences. The register is industry-sponsored.
- Prediction intervals are mildly optimistic (73.3% empirical coverage at the 80% nominal level).
- Gene-marker data are sparse.
- The risk scores are **surveillance-triage signals, not clinical guidance**, and must never be used to select therapy for an individual patient.

---

## License / data

Code released for research reuse. ATLAS data remain subject to Vivli's data-sharing terms and are not included in this repository.
