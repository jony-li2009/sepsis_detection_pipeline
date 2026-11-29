# Early Sepsis Prediction Using Asynchronous Physiologic and Laboratory Data

## A Workflow-Aware Two-Stage Temporal Fusion Transformer

**Jonathan Li** · MIMIC-IV v3.1 · PyTorch / PyTorch Forecasting

This repository accompanies the research draft *SepsisDetection_STS_20261013.docx*. It presents the study design, original figures, and all eight manuscript tables in a GitHub-readable format.

> **Manuscript results:** Performance values below are transcribed from the supplied draft; this documentation update did not retrain models or independently verify those results. Source inconsistencies are identified beside the affected material.

[Overview](#overview) · [Framework](#framework) · [Cohort](#cohort) · [Features](#features-and-preprocessing) · [Training](#training-design) · [Evaluation](#evaluation) · [Results](#manuscript-reported-results) · [Usage](#reproducing-the-study) · [References](#selected-references)

## Overview

Bedside physiologic measurements and laboratory results become available at different times. This study developed a two-stage framework to support sepsis-risk assessment before laboratory availability and refinement afterward:

- **Stage 1 — Physiologic surveillance:** a Temporal Fusion Transformer (TFT) processes six hours of physiologic history and static patient characteristics.
- **Stage 2 — Laboratory-guided risk refinement:** a laboratory encoder and refinement network combine eligible laboratory results with the current representation from the frozen Stage 1 model.
- **Repeated predictions:** both stages produce scores at eligible 30-minute prediction times. Nine heads specialize in distinct lead-time intervals, rather than cumulative “within X hours” outcomes.

The primary cohort comprised **59,938 ICU stays from 46,523 patients**, including **8,626 septic stays**. The draft reports an AUPRC of **0.615** for the two-stage workflow at the **(5, 6]-hour** interval, compared with **0.493** for LSTM and **0.603** for single-stage TFT. Full comparisons and rolling warning metrics appear below.

![Overall study workflow, from MIMIC-IV cohort selection through physiologic surveillance, laboratory refinement, and evaluation](docs/publication/figures/figure-1-study-workflow.png)

*Figure 1. Overall study workflow. Original illustration extracted from the manuscript, created by the student researcher using Microsoft PowerPoint.*

The diagram is a conceptual overview: Stage 2 continues updating every eligible 30 minutes after the first laboratory result, including times without a new result. Stage 1 **parameters** are frozen during Stage 2 training; the physiologic representation is refreshed for the current history.

## Framework

### Stage 1: physiologic surveillance

The TFT receives engineered features from **12 consecutive 30-minute bins**, together with age, recorded sex, ICU type, and admission type. Its learned physiologic representation supplies context to the prediction heads and to Stage 2.

![Stage 1 TFT with variable selection, temporal encoding, attention, static covariates, and prediction heads](docs/publication/figures/figure-2-stage1-physiologic-surveillance.png)

*Figure 2. Stage 1 physiologic surveillance model. Original manuscript illustration.*

### Stage 2: laboratory-guided risk refinement

After the first eligible laboratory result becomes available, Stage 2 combines the latest eligible laboratory values and missingness indicators with the current Stage 1 representation. Laboratory results are available by `storetime` and expire after 24 hours unless replaced. The model continues receiving refreshed physiologic context when laboratory values remain unchanged or expire.

![Original Stage 2 illustration showing laboratory encoding and fusion with the transferred Stage 1 representation](docs/publication/figures/figure-3-stage2-laboratory-refinement.png)

*Figure 3. Stage 2 refinement illustration reproduced from the draft.*

> **Figure/code alignment:** The draft figure depicts additional temporal-encoding and attention blocks. The current [`LabRefinement`](src/sepsis_run/models.py) implementation uses a feed-forward laboratory encoder and refinement network. The original image is preserved here and should be revised before being used as an exact implementation diagram.

### Prediction heads

The nine non-overlapping lead-time intervals are **(0, 1], (1, 2], (2, 3], (3, 4], (4, 5], (5, 6], (6, 8], (8, 10], and (10, 12] hours** before operational sepsis onset. Each interval excludes its lower bound and includes its upper bound. Head outputs are risk signals learned for these intervals, not validated estimates of the exact onset time.

## Cohort

MIMIC-IV v3.1 provides de-identified ICU records from Beth Israel Deaconess Medical Center. The study used adult stays with ICU length of stay between **6 hours and 30 days**, required demographic and timing information, SOFA coverage, and at least one eligible physiologic history. Each history required at least one observed value for every required vital sign.

### Operational outcome definition

Labels were reconstructed using the official MIMIC Sepsis-3 SQL logic. Suspected infection was paired with **SOFA ≥2**, assuming a baseline SOFA score of zero. Culture specimens were not restricted to blood, and culture positivity was not required. A qualifying SOFA assessment ended within **48 hours before to 24 hours after** suspected infection. The selected qualifying SOFA end time provided the operational onset reference. Inputs from septic stays ended strictly before this reference.

These are algorithmic research labels; they are not clinically adjudicated onset times.

<details>
<summary><strong>Table 1. MIMIC-IV source tables and derived concepts</strong></summary>

| Source Table | Description |
| --- | --- |
| patients | Patient demographics |
| admissions | Hospital admission information |
| icustays | ICU admission details |
| chartevents | Bedside physiologic measurements |
| labevents | Laboratory measurements |
| microbiologyevents | Blood culture and microbiology results |
| derived_antibiotic | Antibiotic administration records |
| derived_sofa | SOFA score components |

Names follow the draft; exact versioned BigQuery references are configured in the project SQL and configuration files. [Download CSV](docs/publication/tables/table-1.csv).

</details>

### Baseline characteristics

**Table 2. Baseline demographic and clinical characteristics.**

| Characteristic | Overall | Positive | Negative |
| --- | --- | --- | --- |
| ICU stays, n | 59,938 | 8,626 | 51,312 |
| Patients, n | 46,523 | 8,007 | 40,989a |
| Hospital Admissions, n | 56,407 | 8,546 | 48,660 |
| Age (years), mean ± SD | 63.79 ± 17.16 | 64.70 ± 16.72 | 63.64 ± 17.22 |
| Male, n (%) | 32,878 (54.9%) | 4,879 (56.6%) | 27,999 (54.6%) |
| Female, n (%) | 27,060 (45.1%) | 3,747 (43.4%) | 23,313 (45.4%) |
| ICU type, n (%) |  |  |  |
| MICU | 10,823 (18.1%) | 1,856 (21.5%) | 8,967 (17.5%) |
| CVICU | 9,050 (15.1%) | 1,344 (15.6%) | 7,706 (15.0%) |
| MICU/SICU | 8,868 (14.8%) | 1,420 (16.5%) | 7,448 (14.5%) |
| SICU | 8,750 (14.6%) | 1,262 (14.6%) | 7,488 (14.6%) |
| TSICU | 7,187 (12.0%) | 1,060 (12.3%) | 6,127 (11.9%) |
| CCU | 7,429 (12.4%) | 755 (8.8%) | 6,674 (13.0%) |
| Neuro Intermediate | 5,098 (8.5%) | 504 (5.8%) | 4,594 (9.0%) |
| Neuro SICU | 1,312 (2.2%) | 231 (2.7%) | 1,081 (2.1%) |
| Neuro Stepdown | 1,248 (2.1%) | 134 (1.6%) | 1,114 (2.2%) |
| Otherb | 173 (0.3%) | 60 (0.7%) | 113 (0.2%) |
| Admission Type, n (%) |  |  |  |
| Emergency | 30,011 (50.1%) | 4,929 (57.1%) | 25,082 (48.9%) |
| Urgent | 8,704 (14.5%) | 1,371 (15.9%) | 7,333 (14.3%) |
| Observation Admission | 9,826 (16.4%) | 1,145 (13.3%) | 8,681 (16.9%) |
| Same-day Surgical Admission | 6,947 (11.6%) | 718 (8.3%) | 6,229 (12.1%) |
| Direct Emergency | 2,023 (3.4%) | 231 (2.7%) | 1,792 (3.5%) |
| Elective | 1,752 (2.9%) | 220 (2.6%) | 1,532 (3.0%) |
| Otherc | 675 (1.1%) | 12 (0.1%) | 663 (1.3%) |
| ICU length of stay (days), median (IQR) | 1.72 (1.02 – 3.04) | 3.82 (1.81 – 8.39) | 1.56 (0.97 – 2.66) |
| Hospital length of stay (days), median (IQR) | 6.62 (3.71 – 11.71) | 9.90 (5.66 – 18.47) | 6.09 (3.48 – 10.67) |
| In-hospital death, n (% of ICU stays) | 4,403 (7.3%) | 1,093 (12.7%) | 3,310 (6.5%) |
| First Sepsis onset (hours), median (IQR) | Not applicable | 12.05 (7.98–23.06) | Not applicable |

Patients may contribute both septic and non-septic stays; outcome-specific patient totals are therefore not additive. The manuscript marks this with superscript “a.” “Other” ICU types include Surgery/Vascular/Intermediate, PACU, Intensive Care Unit (ICU), Medicine, Surgery/Trauma, Medicine/Cardiology Intermediate, and Neurology. Other admission types include EU OBSERVATION, DIRECT OBSERVATION, and AMBULATORY OBSERVATION. First sepsis onset is measured in hours after ICU admission. [Download CSV](docs/publication/tables/table-2.csv).

## Features and preprocessing

Physiologic observations were aggregated into **30-minute bins using `charttime`**. Laboratory availability was determined using **`storetime`**. Clipping limits were selected with guidance from an ICU physician; continuous-feature normalization used training-set means and standard deviations.

**Table 3. Feature engineering and preprocessing.**

| Feature Category | Variables | Feature Engineering | Normalization/ Encoding | Model input |
| --- | --- | --- | --- | --- |
| Hemodynamics | HR | μ, σ, Lt, ΔL, log(1+n), F, source | Z-score / embedding | Stage 1 |
| Blood Pressure | SBP, DBP, MAP | μ, σ, Lt, ΔL, log(1+n), F, source | Z-score / embedding | Stage 1 |
| Respiratory | RR | μ, σ, Lt, ΔL, log(1+n), F, source | Z-score / embedding | Stage 1 |
| Oxygenation | SpO2 | μ, σ, Lt, ΔL, log(1+n), F, source | Z-score / embedding | Stage 1 |
| Thermoregulation | Temperature | μ, σ, Lt, ΔL, log(1+n), F, source | Z-score / embedding | Stage 1 |
| Derived features | Shock Index, Pulse Pressure | mean(HR) / mean(SBP); mean(SBP) − mean(DBP) | Z-score | Stage 1 |
| Laboratory Measurements | WBC, Platelets, Creatinine, Bilirubin, Lactate, Hemoglobin | latest value + missingness mask | Z-score | Stage 2 |
| Static Variables | Age, Sex, ICU type, Admission Type | continuous/categorical covariates | Z-score / embedding | Stage 1 |

Here, μ is the bin mean, σ the bin standard deviation, Lₜ the latest measurement, ΔL its change from the preceding bin, n the measurement count, and F the measurement-presence flag. Counts use `log(1+n)`; categorical features use learned embeddings. Hemoglobin is included here because it appears in the manuscript's laboratory Methods and Table 4, although it was omitted from the original Table 3 list. [Download CSV](docs/publication/tables/table-3.csv).

<details>
<summary><strong>Table 4. Clinical clipping ranges and feature construction</strong></summary>

| Variable | Clinical Clip Range | Units | Derived Statistics |
| --- | --- | --- | --- |
| HR | 30 - 220 | bpm | μ, σ, Lt, ΔL, log(1+n), F, source |
| SBP | 40 - 250 | mmHg | μ, σ, Lt, ΔL, log(1+n), F, source |
| DBP | 30 - 200 | mmHg | μ, σ, Lt, ΔL, log(1+n), F, source |
| MAP | 30 - 250 | mmHg | μ, σ, Lt, ΔL, log(1+n), F, source |
| RR | 4 - 60 | Breaths/min | μ, σ, Lt, ΔL, log(1+n), F, source |
| SpO2 | 50 - 100 | % | μ, σ, Lt, ΔL, log(1+n), F, source |
| Temperature | 30 - 45 | C | μ, σ, Lt, ΔL, log(1+n), F, source |
| Shock Index | 0 - 5 |  | mean(HR) / mean(SBP) |
| Pulse Pressure | 0 - 150 | mmHg | mean(SBP) − mean(DBP) |
| White blood cell | 0 - 100 | K/uL | Latest value |
| Platelet count | 0 – 1200 | K/uL | Latest value |
| Hemoglobin | 0 – 20 | g/dL | Latest value |
| Total bilirubin | 0 – 50 | mg/dL | Latest value |
| Lactate | 0 - 20 | mmol/L | Latest value |
| Creatinine | 0 – 20 | mg/dL | Latest value |

Ranges and units are reproduced from the manuscript. [Download CSV](docs/publication/tables/table-4.csv).

</details>

Missing continuous values in TFT inputs use zero placeholders after normalization, accompanied by presence/missingness indicators. The LSTM baseline forward-fills physiologic features only within its current lookback window, preserves the original masks, and retains zero where no preceding value exists. No backward filling is used. Unavailable or expired laboratory values are masked.

## Training design

Patients were assigned to approximately **70% training, 15% validation, and 15% test** partitions, with every stay from a patient kept in one partition. Stage 1 was trained first; its selected parameters were then frozen for Stage 2 training.

- **Positive stays:** retain eligible windows within each head's interval; their window weights sum to one per stay/head. Other heads are masked for that positive window.
- **Negative stays:** uniformly sample one eligible window per stay/head per epoch, with resampling across epochs and sufficient follow-up before ICU discharge.
- **Loss:** masked weighted binary cross-entropy, with head-specific positive-class weights based on eligible negative-to-positive training stay counts.
- **Model selection:** lowest balanced validation BCE, evaluated over all eligible validation windows.
- **Reported settings:** Adam, learning rate `0.001`, dropout `0.1`, up to `30` epochs, and one saved checkpoint per epoch; early stopping disabled for the configured GPU experiments.

**Table 5. Dataset composition by stage and partition.**

| Stage | Characteristic | Group | Train, n | Validation, n | Test, n |
| --- | --- | --- | --- | --- | --- |
| Stage 1 | ICU Stays | Overall | 41,996 | 8,944 | 8,998 |
| Stage 1 | ICU Stays | Positive | 6,132 | 1,212 | 1,282 |
| Stage 1 | ICU Stays | Negative | 35,864 | 7,732 | 7,716 |
| Stage 1 | Unique Patients | Overall | 32,578 | 6,965 | 6,980 |
| Stage 1 | Unique Patients | Positive | 5,664 | 1,139 | 1,204 |
| Stage 1 | Unique Patients | Negative | 28,632 | 6,198 | 6,159 |
| Stage 1 | Prediction Windows | Overall | 3,147,603 | 666,000 | 681,399 |
| Stage 1 | Prediction Windows | Positive | 78,899 | 15,980 | 16,498 |
| Stage 1 | Prediction Windows | Negative | 3,068,704 | 650,020 | 664,901 |
| Stage 2 | ICU Stays | Overall | 40,291 | 8,589 | 8,652 |
| Stage 2 | ICU Stays | Positive | 5,264 | 1,030 | 1,098 |
| Stage 2 | ICU Stays | Negative | 35,027 | 7,559 | 7,554 |
| Stage 2 | Unique Patients | Overall | 31,502 | 6,737 | 6,755 |
| Stage 2 | Unique Patients | Positive | 4,944 | 980 | 1,049 |
| Stage 2 | Unique Patients | Negative | 28,020 | 6,073 | 6,038 |
| Stage 2 | Prediction Windows | Overall | 3,038,620 | 645,678 | 657,637 |
| Stage 2 | Prediction Windows | Positive | 69,658 | 14,201 | 14,366 |
| Stage 2 | Prediction Windows | Negative | 2,968,962 | 631,477 | 643,271 |

Window counts describe the **available candidate pools**, not the number sampled in one epoch. Positive and negative patient counts can overlap within a split; patients do not overlap across splits. [Download CSV](docs/publication/tables/table-5.csv).

## Evaluation

### Interval-specific discrimination

Each head was evaluated using positive windows from its assigned interval and eligible windows from operationally non-septic stays. AUPRC was the primary discrimination metric; the draft also describes AUROC and sensitivity. The LSTM and single-stage TFT baselines respected the same laboratory availability rules. The matched post-laboratory comparison assessed the additional predictive value of Stage 2 over Stage 1.

### Rolling early-warning evaluation

The manuscript describes predictions at every eligible 30-minute time point, using Stage 1 before laboratory availability and Stage 2 afterward. An alert is generated when **any head** exceeds its threshold. Thresholds target **80% event sensitivity on validation data** and remain fixed for testing; observed test sensitivity can differ.

The draft scores non-septic times only when 12 hours of follow-up remain before discharge. Consecutive positive predictions form one episode; a negative prediction or eligibility gap ends it.

| Metric | Definition |
| --- | --- |
| Event sensitivity | Percentage of eligible septic stays with any warning within 12 hours before operational onset. |
| First-alert precision | Percentage of evaluated first alerts occurring within 12 hours before onset; first alerts in non-septic stays or earlier than that window are false for this timing-specific metric. |
| Warning lead time | Time from the first warning within the detection window to onset; median and IQR among detected stays. |
| False-alert episodes per patient-day | Episodes in non-septic stays divided by their eligible monitored hours / 24. |
| Non-septic stays alerted | Percentage of eligible non-septic stays receiving at least one warning. |
| Time in alert | Percentage of eligible non-septic monitoring intervals with a positive warning. |

Event sensitivity considers any qualifying warning; first-alert precision considers only the first warning per stay. This distinction is part of the manuscript's evaluation definition.

## Manuscript-reported results

The tables in this section reproduce the draft's numbers. They are not newly generated evaluation outputs. Different intervals can have different eligible populations and positive prevalence, so their AUPRC values should not be interpreted as directly comparable measures of difficulty.

### Comparison with LSTM and single-stage TFT

**Table 6. AUPRC by prediction lead-time interval.**

| Lead-time interval (hours) | LSTM | Single-stage TFT | Two-stage workflow |
| --- | --- | --- | --- |
| (0-1] | 0.621 | 0.783 | 0.795 |
| (1-2] | 0.587 | 0.771 | 0.767 |
| (2-3] | 0.572 | 0.692 | 0.712 |
| (3-4] | 0.542 | 0.661 | 0.673 |
| (4-5] | 0.513 | 0.634 | 0.632 |
| (5-6] | 0.493 | 0.603 | 0.615 |
| (6-8] | 0.452 | 0.579 | 0.587 |
| (8-10] | 0.423 | 0.542 | 0.559 |
| (10-12] | 0.384 | 0.493 | 0.512 |

Transposed from the manuscript for easier reading; values are unchanged. [Download CSV](docs/publication/tables/table-6.csv).

### Incremental value of laboratory refinement

**Table 7. Stage 1 and Stage 2 AUPRC on the draft's matched post-laboratory comparison.**

| Prediction lead-time interval (hours) | Stage 1 AUPRC | Stage 2 AUPRC | ΔAUPRC |
| --- | --- | --- | --- |
| (0-1] | 0.717 | 0.795 | 0.078 |
| (1-2] | 0.671 | 0.767 | 0.096 |
| (2-3] | 0.643 | 0.712 | 0.069 |
| (3-4] | 0.612 | 0.673 | 0.061 |
| (4-5] | 0.565 | 0.632 | 0.067 |
| (5-6] | 0.532 | 0.615 | 0.083 |
| (6-8] | 0.481 | 0.587 | 0.106 |
| (8-10] | 0.438 | 0.559 | 0.121 |
| (10-12] | 0.401 | 0.512 | 0.111 |

ΔAUPRC is Stage 2 minus Stage 1. The largest reported gain is **0.121** in the **(8, 10]-hour** interval. [Download CSV](docs/publication/tables/table-7.csv).

### Rolling early-warning performance

**Table 8. Rolling early-warning performance on the held-out test set, as reported in the draft.**

| Model | Event sensitivity (%) | First-alert precision (%) | Warning lead time, median (IQR), h | False-alert episodes / non-septic patient-day | Non-septic stays alerted (%) | Non-septic time in alert (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 1 TFT | 80.02 | 45.6 | 4.2 (3.1 – 5.6) | 0.14 | 9.13 | 5.12 |
| Two-stage workflow | 80.24 | 50.2 | 4.5 (3.4 – 5.4) | 0.11 | 8.93 | 4.93 |
| LSTM | 78.12 | 40.5 | 3.4 (2.4 – 4.1) | 0.23 | 11.23 | 7.32 |
| Single-stage TFT | 80.13 | 48.2 | 4.3 (3.1 – 5.1) | 0.18 | 9.02 | 5.02 |

Warning lead time is summarized among detected septic stays. False-alert burden uses eligible monitoring periods in non-septic stays. [Download CSV](docs/publication/tables/table-8.csv).

> **Source discrepancy:** Table 8 and the conclusion report two-stage first-alert precision as **50.2%**, whereas the abstract and rolling-results paragraph report **50.02%**. The table above preserves **50.2%** from the source table; the discrepancy requires confirmation against the evaluation output.

### Interpretation

The draft describes SHAP analyses for both stages but supplies no SHAP figure or numerical attribution table. No additional interpretation graphic has been created for this README.

## Discussion and limitations

The study examines whether staging physiologic surveillance and laboratory refinement can improve predictive performance while respecting information availability. Rolling metrics complement interval-specific discrimination by measuring warning timeliness and alert burden.

The analysis is retrospective and based on one hospital system. Operational onset is rule-based, and six-hour history requirements limit coverage of early-onset cases. Vital-sign timing assumes bedside availability at `charttime`; laboratory timing uses recorded result availability. The study does not demonstrate that alerts changed clinical decisions or improved outcomes. External and prospective validation remain necessary.

## Reproducing the study

The original operational README is preserved in full as **[README.workflow-backup-2026-11-29.md](README.workflow-backup-2026-11-29.md)**. It contains detailed data preparation, packaging, local training, and remote GPU instructions.

### Installation

Use Python 3.11 or 3.12 with the project's pinned training dependencies:

```bash
python -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -c configs/lightning_constraints.txt -e '.[train]'
sepsis-run --help
```

The Python package is `sepsis_run`; the command is `sepsis-run`. Existing data folders and experiment identifiers retain historical names for compatibility.

### Data access and training

MIMIC-IV requires credentialed PhysioNet access and the applicable data-use agreement. Raw extracts, patient-level training arrays, credentials, and model-output bundles are not distributed through this repository. Configure authorized data access before extraction; the training commands below require locally prepared data.

```bash
# Build the non-overlapping lead-time targets from the prepared feature store.
python scripts/prepare_lead_time_data.py \
  --config configs/minimum_vitals_v9_6h.yaml --lookback 6

# Verify the local model paths before training.
python scripts/train_local.py \
  --config configs/minimum_vitals_v9_6h.yaml \
  --sampling lead_time --negative-sampling per_stay_head \
  --prefix v9pshmac --check
```

For remote GPU training, see the [Kaggle guide](notebooks/kaggle_v9_setup.md) and [two-GPU notebook](notebooks/kaggle_v9_per_stay_head.ipynb). The experiment configuration is [minimum_vitals_v9_6h.yaml](configs/minimum_vitals_v9_6h.yaml). Detailed execution instructions and the distinction between development experiments and final rolling evaluation remain in the operational README.

### Repository layout

```text
src/sepsis_run/          Data preparation, models, training, evaluation utilities
scripts/                Extraction audits, dataset construction, training launchers
configs/                Cohort, feature, training and environment configurations
notebooks/              Local and remote workflow notebooks
vendor/mimic-code/      Pinned official Sepsis-3 SQL and provenance
report/                 Protocol decisions and aggregate analysis records
docs/publication/       Extracted manuscript figures, table CSVs, and provenance
```

## Selected references

1. Singer M, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*. 2016;315:801–810. [DOI](https://doi.org/10.1001/jama.2016.0287).
2. Johnson AEW, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*. 2023;10:1. [DOI](https://doi.org/10.1038/s41597-022-01899-x).
3. Johnson A, et al. MIMIC-IV (version 3.1). *PhysioNet*. 2024. [DOI](https://doi.org/10.13026/kpb9-mt58).
4. Lim B, Arık SÖ, Loeff N, Pfister T. Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*. 2021;37:1748–1764. [DOI](https://doi.org/10.1016/j.ijforecast.2021.03.012).
5. Collins GS, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. [DOI](https://doi.org/10.1136/bmj-2023-078378).
6. Moor M, et al. Predicting sepsis using deep learning across international sites: a retrospective development and validation study. *eClinicalMedicine*. 2023;62:102124. [DOI](https://doi.org/10.1016/j.eclinm.2023.102124).
7. Reyna MA, et al. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*. 2020;48:210–217. [DOI](https://doi.org/10.1097/CCM.0000000000004145).
8. Daluwatte C, Yaghouby F, Scully C. A framework to characterize the performance of early warning index alarm systems for patient monitoring. *MethodsX*. 2019;6:1660–1667. [DOI](https://doi.org/10.1016/j.mex.2019.07.003).

## Source and attribution

This README adapts the supplied research draft by **Jonathan Li**. Figure images were extracted directly from the Word document without alteration; original figure and table numbering is retained. Tables were converted to Markdown and downloadable CSV files, with merged headers expanded and obvious header spelling errors corrected. Extraction details and source checksums are recorded in [publication provenance](docs/publication/provenance.json). No journal acceptance or publication status is implied.
