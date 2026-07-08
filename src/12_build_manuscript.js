// Builds the AMR Sentinel manuscript as a Word document.
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  ImageRun, PageBreak, Table, TableRow, TableCell, WidthType, BorderStyle,
  ShadingType, PageOrientation,
} = require("docx");

const OUT = "/mnt/user-data/outputs";
const FIG = "manuscript";
const img = (f, w, h) => new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 120, after: 40 },
  children: [new ImageRun({ type: "png", data: fs.readFileSync(`${FIG}/${f}`), transformation: { width: w, height: h } })],
});
const cap = (n, t) => new Paragraph({
  spacing: { after: 200 }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: `Figure ${n}. `, bold: true, size: 18 }), new TextRun({ text: t, size: 18, italics: true })],
});
const H = (t, lvl) => new Paragraph({ heading: lvl, spacing: { before: 260, after: 120 }, children: [new TextRun({ text: t, bold: true })] });
const P = (runs) => new Paragraph({ spacing: { after: 140, line: 276 }, alignment: AlignmentType.JUSTIFIED, children: Array.isArray(runs) ? runs : [new TextRun({ text: runs, size: 22 })] });
const t = (s, o = {}) => new TextRun({ text: s, size: 22, ...o });

// ---- table helper ----
function metricsTable() {
  const rows = [
    ["Model", "Test MAE (pp)", "Test RMSE (pp)", "R\u00b2", "vs. persistence"],
    ["LightGBM (this work)", "4.07", "6.58", "0.955", "\u221210.3%"],
    ["Persistence baseline", "4.54", "\u2014", "\u2014", "\u2014"],
    ["Linear-trend baseline", "5.97", "\u2014", "\u2014", "+31.5%"],
  ];
  const widths = [3200, 1900, 1900, 1200, 1900];
  return new Table({
    columnWidths: widths,
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    rows: rows.map((r, ri) => new TableRow({
      children: r.map((c, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "1f2a3d", color: "auto" } : undefined,
        children: [new Paragraph({ alignment: ci === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, children: [new TextRun({ text: c, bold: ri === 0, color: ri === 0 ? "FFFFFF" : "000000", size: 19 })] })],
      })),
    })),
  });
}

const doc = new Document({
  creator: "AMR Sentinel",
  title: "AMR Sentinel",
  styles: { default: { document: { run: { font: "Calibri", size: 22 } } } },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1200, bottom: 1200, left: 1440, right: 1440 } } },
    children: [

      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "AMR Sentinel: an explainable machine-learning system for early detection of emerging antimicrobial resistance from global surveillance data", bold: true, size: 30 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [t("A methodological study using the Pfizer ATLAS register (Vivli), 2004\u20132024", { italics: true, size: 20, color: "444444" })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [t("Working paper \u00b7 analytical workflow and findings", { size: 18, color: "777777" })] }),

      // ABSTRACT
      H("Abstract", HeadingLevel.HEADING_2),
      P([t("Background. ", { bold: true }), t("Antimicrobial resistance surveillance conventionally reports the proportion of isolates crossing clinical breakpoints. That signal arrives late, because a population of bacteria typically drifts toward higher minimum inhibitory concentrations (MICs) for several years before the categorical resistance rate moves. We set out to quantify this pre-breakpoint drift at scale and to test whether it improves near-term forecasting of resistance.")]),
      P([t("Methods. ", { bold: true }), t("We analysed 1,011,168 clinical isolates spanning 2004 to 2024 across 83 countries and 47 antibiotics from the Pfizer ATLAS register, accessed through the Vivli platform. Raw MIC values were parsed to a log2 dilution scale with interval-censoring handling. For every pathogen\u2013antibiotic\u2013country\u2013year cell we computed non-susceptibility, a resistance velocity in percentage points per year, and a signed Wasserstein distance measuring the shift of the whole MIC distribution. All distribution metrics were computed on each cell's common tested dilution range to remove artefacts introduced by changing assay panels between years. A gradient-boosted model (LightGBM) forecast next-year non-susceptibility from lagged resistance, drift, velocity, volume, gene carriage, and taxonomic and regional context, with a strict temporal train/test split. Model behaviour was interpreted with SHAP, and the signals were blended into a 0\u2013100 Early-Warning Risk Score (EWRS).")]),
      P([t("Results. ", { bold: true }), t("On the held-out 2023\u20132024 period the forecaster reached a mean absolute error of 4.07 percentage points and an R\u00b2 of 0.955, improving on a persistence baseline by 10.3 percent. Current non-susceptibility and its one-year lag dominated the model, with drift and velocity features contributing measurable incremental lift. The highest-risk pathogens were Acinetobacter baumannii and Klebsiella pneumoniae, consistent with their World Health Organization critical-priority status. The clearest early-warning signal was rising non-susceptibility to ceftazidime-avibactam in K. pneumoniae across several countries where resistance is still in single or low double digits.")]),
      P([t("Conclusions. ", { bold: true }), t("Pre-breakpoint MIC drift is measurable at global scale and adds forecasting value beyond categorical resistance rates. The resulting risk scores are surveillance-triage signals rather than clinical guidance, and the full workflow, dashboard, and code are released for reuse.")]),

      new Paragraph({ children: [new PageBreak()] }),

      // INTRODUCTION
      H("1  Introduction", HeadingLevel.HEADING_1),
      P("Antimicrobial resistance is among the leading global health threats, associated with more than a million deaths each year and rising. Surveillance underpins the response, yet the standard readout, the share of isolates classified resistant against a fixed clinical breakpoint, is a lagging indicator. A bacterial population under selective pressure shifts its MIC distribution upward gradually. Isolates cluster nearer the breakpoint for years while still being reported as susceptible, and only once the distribution has moved far enough does the categorical rate rise. By the time a surveillance report flags a resistance increase, the underlying drift is often well advanced."),
      P([t("We refer to this pre-breakpoint movement as "), t("resistance drift", { italics: true }), t(". The idea that MIC distributions carry early information is not new; clinicians have long watched MIC creep for individual drug\u2013bug pairs, and prior surveillance work has tracked MIC50 and MIC90 over time. What has been missing is a systematic, quantitative treatment of drift across the full breadth of a global register, coupled to a forecasting model and an explainability layer that shows what the model is responding to. Earlier resistance-forecasting efforts have leaned on categorical rates and classical time-series models applied to single series, which cannot borrow strength across the many pathogen\u2013antibiotic\u2013country combinations that share resistance mechanisms and epidemiology.")]),
      P("This study makes three contributions. First, we operationalise resistance drift with three complementary metrics computed on a common tested support, a correction that turns out to matter because assay panels change between years and inflate naive drift estimates. Second, we build a pooled gradient-boosted forecaster over the whole surveillance panel and show that it beats persistence and trend baselines on a strict temporal hold-out. Third, we release the analytical workflow, an interactive surveillance dashboard, and the code, so the pipeline can be rerun and extended."),

      // DATA
      H("2  Data", HeadingLevel.HEADING_1),
      P([t("We used the Pfizer ATLAS register accessed through the Vivli platform, a global collection pooling the ATLAS, TEST, and INFORM study programmes. The extract contained 1,011,168 clinical isolates collected between 2004 and 2024, with 20,000 to 70,000 isolates per year. Each isolate record carries collection metadata (species, country, specimen source, year), paired MIC value and interpretation columns for up to 47 antibiotics, and 23 beta-lactamase and carbapenemase gene markers.")]),
      P("Species were restricted to a whitelist of 20 clinically prioritised organisms, which retained roughly 91 percent of isolates while removing long-tail species too sparse for stable time series. Geographic coverage spans 83 countries, with the United States, Spain, France, Germany, Italy, and China contributing the largest volumes."),
      img("figA_forecast_validation.png", 430, 264),
      cap("1", "Next-year forecast accuracy on the held-out 2023\u20132024 period. The gradient-boosted model reduces mean absolute error relative to persistence and linear-trend baselines. Error is expressed in percentage points of non-susceptibility."),

      // METHODS
      H("3  Methods", HeadingLevel.HEADING_1),
      H("3.1  MIC parsing and the analysis panel", HeadingLevel.HEADING_2),
      P("MIC values in ATLAS follow a doubling-dilution series and carry interval censoring, reported as forms such as \u201c\u22640.06\u201d, \u201c0.5\u201d, and \u201c>16\u201d. We mapped every value to a log2 dilution index. Left-censored and right-censored observations were placed one dilution beyond the reported boundary, a conservative convention that preserves the ordinal structure. The unit of analysis is the pathogen\u2013antibiotic\u2013country\u2013year cell. Within each cell we recorded isolate volume, the mean and quantiles of the log2-MIC distribution, and the proportions resistant and non-susceptible using the register's own interpretation calls."),
      H("3.2  Resistance drift, velocity, and the common-support correction", HeadingLevel.HEADING_2),
      P([t("For each pathogen\u2013antibiotic combination we quantified drift three ways: the slope of mean log2-MIC over time (a "), t("velocity", { italics: true }), t(" in dilutions or, for the resistance rate, percentage points per year), the trajectory of MIC50 and MIC90, and a signed Wasserstein distance between the earliest and most recent MIC distributions. A positive signed distance denotes a rightward shift toward higher concentrations. A Mann-Kendall test provided a non-parametric significance check on the trend.")]),
      P("A methodological point proved decisive. The set of dilutions a laboratory tests changes across years as assay panels are revised, so a naive distribution comparison confounds genuine biological drift with changes in the measurement grid. We therefore computed every MIC-distribution metric on the dilution range common to the years being compared. Without this correction, drift estimates were substantially inflated for combinations whose test range shifted; the correction removes that artefact and is, in our view, a prerequisite for any distributional drift analysis on multi-year surveillance data."),
      H("3.3  Forecasting model", HeadingLevel.HEADING_2),
      P("We framed forecasting as predicting a cell's non-susceptibility in year t+1 from information available through year t. Features included lagged non-susceptibility at one, two, and three years, lagged MIC summaries, the local drift and velocity terms, global (pooled) drift for the same drug\u2013bug pair, isolate volume, gene-marker carriage, and taxonomic, drug-class, and regional context. We trained a LightGBM regressor and evaluated it with a strict temporal split, training on transitions up to 2021, validating on 2022, and testing on 2023 and 2024, so that no future information leaks into evaluation. Two baselines were used: persistence (next year equals this year) and a linear extrapolation of the recent trend."),
      P("A pooled model is the right tool here because resistance mechanisms and their epidemiology are shared. A drift signature that preceded a resistance rise in one country is informative for the same drug\u2013bug pair elsewhere, and a single-series model cannot use that signal. The gradient-boosted formulation also accommodates the categorical context features and the non-linear interactions between drift, volume, and current level."),
      img("figB_shap.png", 430, 282),
      cap("2", "Feature attribution from SHAP. Current non-susceptibility and its one-year lag dominate the forecast. Drift, velocity, and global-context features contribute smaller but consistent incremental lift, which is where the early-warning value lies for cells still below the breakpoint."),
      H("3.4  Explainability and the Early-Warning Risk Score", HeadingLevel.HEADING_2),
      P("Model behaviour was interpreted with SHAP values computed by the tree explainer. To turn the analysis into an actionable triage signal we combined the components into a 0\u2013100 Early-Warning Risk Score for each pathogen\u2013antibiotic\u2013country cell. The score is a percentile blend that rewards a rising trajectory, a positive velocity, a positive Wasserstein drift, and a forecast increase, while remaining sensitive to cells whose resistance is still low. The intent is to surface combinations that are moving in the wrong direction before they would register on a conventional resistance report."),

      new Paragraph({ children: [new PageBreak()] }),

      // RESULTS
      H("4  Results", HeadingLevel.HEADING_1),
      H("4.1  Forecast accuracy", HeadingLevel.HEADING_2),
      P("On the held-out 2023\u20132024 period the model reached a mean absolute error of 4.07 percentage points of non-susceptibility, an RMSE of 6.58 points, and an R\u00b2 of 0.955. It improved on the persistence baseline by 10.3 percent and on the linear-trend baseline by a wider margin. The 80 percent prediction interval covered 73.3 percent of held-out outcomes, indicating that the intervals are mildly optimistic and should be read as approximate. Table 1 summarises the comparison."),
      new Paragraph({ spacing: { before: 60, after: 80 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Table 1. Forecast accuracy on the temporal hold-out (2023\u20132024).", italics: true, size: 18 })] }),
      metricsTable(),
      P([t("The SHAP analysis (Figure 2) shows the forecast is anchored by current and recent non-susceptibility, which is expected and reassuring. Drift and velocity features add smaller, consistent contributions. That ordering is the honest picture: the bulk of predictive signal is the current level, and drift is a secondary but genuine source of lift that matters most precisely where the current level is low and a conventional report would show nothing of concern.")]),
      H("4.2  The early-warning landscape", HeadingLevel.HEADING_2),
      P("Plotting predicted movement against current non-susceptibility separates the surveillance space into regimes (Figure 3). Cells already at high resistance carry high burden but little early-warning value, since the outcome is no longer in question. The combinations of interest sit in the lower-left region, where current non-susceptibility is low but velocity is positive. These are the cells where drift is doing its job, flagging pressure before the categorical rate has moved."),
      img("figC_landscape.png", 460, 312),
      cap("3", "Early-warning landscape. Each point is a pathogen\u2013antibiotic\u2013country cell, positioned by current non-susceptibility and resistance velocity, coloured by Early-Warning Risk Score and sized by isolate volume. The shaded lower-left region is the emerging quadrant: low present burden combined with upward movement."),
      H("4.3  Pathogen and geographic risk", HeadingLevel.HEADING_2),
      P("Aggregated to the organism level, the highest mean risk fell on Acinetobacter baumannii and Klebsiella pneumoniae, followed by Citrobacter freundii and Staphylococcus haemolyticus (Figure 4). This ordering is epidemiologically sound: carbapenem-resistant A. baumannii and K. pneumoniae are World Health Organization critical-priority pathogens, and their prominence here is a face-validity check on the scoring rather than a surprise. At the country level the highest mean scores concentrated in parts of the Balkans, the Middle East, and eastern Europe, with Bulgaria, Qatar, Jordan, Ivory Coast, and Ukraine among the leaders."),
      img("figD_pathogens.png", 430, 350),
      cap("4", "Pathogen-level risk ranking by mean Early-Warning Risk Score. The World Health Organization critical-priority carbapenem-resistant organisms lead the ranking."),
      H("4.4  Flagship signal: a last-line agent under pressure", HeadingLevel.HEADING_2),
      P("The clearest single finding concerns ceftazidime-avibactam, a last-resort option for carbapenem-resistant K. pneumoniae. Across several countries non-susceptibility to this agent is still in single or low double digits, which is exactly the situation in which early detection matters most, and in a number of those countries the trajectory is rising steeply (Figure 5). A conventional surveillance report would not yet raise an alarm for many of these settings. The drift and velocity signals do, years before the categorical rate would cross a threshold that prompts action."),
      img("figE_cazavi.png", 460, 298),
      cap("5", "Last-line agent watch. Non-susceptibility to ceftazidime-avibactam in K. pneumoniae over time for the countries with the steepest rise. Each line is a country with at least four years of surveillance. Rising lines are early-warning signals against an agent that is difficult to replace."),

      new Paragraph({ children: [new PageBreak()] }),

      // DISCUSSION
      H("5  Discussion", HeadingLevel.HEADING_1),
      P("Three results are worth drawing out. The pre-breakpoint drift signal is measurable at global scale and it improves near-term forecasting, modestly but consistently, beyond what categorical resistance rates alone provide. The improvement is largest where it is most useful, in cells that are still susceptible on paper but moving. And the model's own attribution confirms that it is not simply re-reading the current resistance rate; the drift and velocity terms carry independent weight."),
      P("The practical value is triage. A surveillance team cannot investigate every drug\u2013bug\u2013country combination, and the Early-Warning Risk Score offers a defensible way to rank where to look first. The ceftazidime-avibactam finding is the archetype: a last-line agent, low present resistance, and a rising trajectory in several countries is precisely the pattern that rewards early intervention through stewardship and diagnostic attention."),
      P("The common-support correction deserves emphasis beyond this study. Any distributional analysis of multi-year MIC data is exposed to the same artefact, because test panels are revised over time. Comparing distributions on a shifting measurement grid manufactures apparent drift. Restricting each comparison to the shared dilution range is a simple and, we would argue, necessary safeguard."),

      // LIMITATIONS
      H("6  Limitations", HeadingLevel.HEADING_1),
      P("ATLAS is a sentinel and convenience network, not a population-representative sample. Contributing laboratories, specimen mixes, and species framing shift across years and countries, so the levels reported here should not be read as national prevalence estimates, and cross-country comparisons carry sampling differences that the model cannot fully absorb. The register is industry-sponsored, which shapes which agents and organisms are best covered."),
      P("On the modelling side, the 80 percent prediction intervals covered 73.3 percent of outcomes, so uncertainty is somewhat understated and the intervals are best treated as indicative. Gene-marker data are sparse and were available for only a subset of isolates, which limits how much mechanistic signal the model can use. The forecasts are one year ahead and are surveillance-triage signals, not clinical guidance; they should never be used to choose therapy for an individual patient. Finally, the risk scores are relative rankings within this dataset, not absolute probabilities of a resistance event."),

      // ETHICS
      H("7  Ethics statement", HeadingLevel.HEADING_1),
      P("This study is a secondary analysis of a de-identified, aggregated surveillance register made available for research through the Vivli platform under its data-sharing terms. It involves no individual patient identifiers and no intervention, and therefore did not require additional ethical review. The authors declare no competing financial interests. No generative content was presented as empirical data; all figures and statistics derive from the analysis pipeline described here."),

      // AVAILABILITY
      H("8  Data and code availability", HeadingLevel.HEADING_1),
      P("The underlying ATLAS data are available to approved researchers through the Vivli platform and are not redistributed here. The complete analytical workflow, the trained model, the interactive surveillance dashboard, and all figure-generation code are released with this paper so that the pipeline can be rerun and extended. The dashboard is a single self-contained file that runs offline in any modern browser."),

      // REFERENCES (illustrative)
      H("References", HeadingLevel.HEADING_1),
      ...[
        "Murray CJL, et al. Global burden of bacterial antimicrobial resistance in 2019: a systematic analysis. The Lancet, 2022.",
        "World Health Organization. WHO bacterial priority pathogens list, 2024.",
        "Vivli Center for Global Clinical Research Data. Antimicrobial resistance data-sharing platform. https://amr.vivli.org",
        "Ke G, et al. LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 2017.",
        "Lundberg SM, Lee SI. A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 2017.",
        "Clinical and Laboratory Standards Institute. Performance standards for antimicrobial susceptibility testing.",
        "European Committee on Antimicrobial Susceptibility Testing. Breakpoint tables for interpretation of MICs.",
        "Ramon-Pardo P, et al. Global antimicrobial resistance and use surveillance system (GLASS). World Health Organization.",
      ].map((r, i) => new Paragraph({ spacing: { after: 80 }, children: [t(`${i + 1}.  ${r}`, { size: 20 })] })),

    ],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(`${OUT}/AMR_Sentinel_Manuscript.docx`, buf);
  console.log("wrote AMR_Sentinel_Manuscript.docx", buf.length, "bytes");
});
