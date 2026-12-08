# Birmingham Road Collision Severity Classification

![Dataset: DfT STATS19](https://img.shields.io/badge/Data-DfT%20STATS19-17324D?style=flat-square)
![Coverage: 2024–2025](https://img.shields.io/badge/Coverage-2024--2025-087F88?style=flat-square)
![Evaluation: chronological holdout](https://img.shields.io/badge/Evaluation-Chronological%20holdout-526477?style=flat-square)
[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NumanIqbal69/birmingham-road-collision-severity-CMP6202/blob/main/CMP6202_Final_Colab.ipynb)

**How many serious or fatal collisions can a model identify, and how many false alerts come with that?**

This project uses **4,603 police-reported injury collisions** in Birmingham from 2024–2025. It compares six classifiers for distinguishing **slight** from **serious or fatal** severity using road, time, environmental and vehicle features.

[Results](#results) · [Method](#method) · [Run in Colab](#run-in-colab) · [Run locally](#run-locally) · [Project files](#project-files)

## Results

XGBoost achieved the highest **mean average precision (AP)** in development validation, at **0.3054**. Gradient boosting and random forest were close, so the small lead should be interpreted alongside the variation across folds.

**Retrospective holdout · July–December 2025 · 1,183 collisions · fixed threshold 0.41**

| Severe-case recall | Severe-class precision | Average precision | ROC-AUC |
| ---: | ---: | ---: | ---: |
| **87.20%** | **26.65%** | **0.3351** | **0.6623** |

At that threshold, the model identified **218 of 250** serious or fatal collisions. It missed **32** and flagged **600** slight collisions. That is roughly three false alerts for every severe case identified, a key trade-off for anyone using the scores to prioritise reviews.

[Holdout metrics](results/test_metrics_locked.csv) · [Selected model and thresholds](results/locked_selection.json) · [Confusion matrix](results/08_confusion_locked.png)

<p align="center">
  <img src="results/04_cv.png" width="700" alt="Development average precision across six classifiers. XGBoost, gradient boosting and random forest are close. Error bars show standard deviation across four folds.">
</p>

*Development comparison. Bars show mean AP and whiskers show the standard deviation across four folds.*

## Method

```mermaid
flowchart LR
    A["STATS19 collision and vehicle data"] --> B["One row per collision"]
    B --> C["Four forward validation folds"]
    C --> D["Select model and threshold on development data"]
    D --> E["Evaluate on later holdout"]
```

- **Data preparation.** Filter records to Birmingham and aggregate linked vehicle records to collision level. The comparison uses road, time and environmental features, with vehicle features added in the enriched setting.
- **Chronological evaluation.** Use January 2024–June 2025 for development and July–December 2025 for the retrospective holdout. Fit preprocessing inside each training fold to prevent validation data from influencing imputation, scaling or encoding.
- **Model comparison.** Test 29 configurations across a dummy baseline, logistic regression, decision tree, random forest, gradient boosting and XGBoost. Select by mean forward-validation AP. Choose operating thresholds using out-of-fold development predictions and the recall-weighted F2 score.

The data describe collisions reported to police. The findings apply to recorded severity among those collisions. Estimating collision risk per journey or using the model operationally would require additional data and validation.

[Validation folds](results/folds.csv) · [All candidate settings](results/all_cv_candidates.csv) · [Feature dictionary](results/feature_dictionary.csv)

## Run in Colab

1. Download the repository and extract it. Open a terminal in the directory that contains `data/` and build the notebook’s input archive:

   ```powershell
   python -m zipfile -c CMP6202_Final.zip data
   ```

2. Put `CMP6202_Final.zip` directly in **Google Drive → My Drive**. Open the notebook with the Colab badge above, or upload [the notebook](CMP6202_Final_Colab.ipynb) to Colab.
3. Select **Runtime → Run all** and authorise Drive access. To upload the input through the notebook instead, set `USE_GOOGLE_DRIVE = False` in the first code cell and select the ZIP when prompted.
4. Check the five verified source hashes and `Passed checks: 23`. The final cell prints the location of `CMP6202_Final_Results.zip`. With Drive enabled, it also copies the ZIP to My Drive.

> [!WARNING]
> Before running with Drive enabled, rename or back up an existing `CMP6202_Final_Results.zip` that you want to keep. The export replaces a file with that name in My Drive.

> [!NOTE]
> Use Colab’s supplied libraries. The local requirements are for running on your computer. The notebook recomputes model selection and metrics, so compare `versions.json` if a fresh run differs from the saved results.

## Run locally

From the repository root, move the existing `results/` folder outside the project before running the script so the saved outputs stay available for comparison. On Windows PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe analysis.py
```

On macOS or Linux, use `python3` to create the environment and `.venv/bin/python` for the last two commands. The script writes fresh outputs to `results/` and places the results ZIP in the project’s parent directory.

## Project files

| Location | Contents |
| --- | --- |
| [`CMP6202_Final_Colab.ipynb`](CMP6202_Final_Colab.ipynb) | Notebook for end-to-end reproduction |
| [`analysis.py`](analysis.py) | Documented Python script for local execution |
| [`requirements-local.txt`](requirements-local.txt) | Local Python dependencies |
| [`data/`](data/) | Four original STATS19 CSV files and the accompanying Excel data guide |
| [`results/`](results/) | Saved metrics, validation checks, predictions and figures |
| [`results/source_manifest.csv`](results/source_manifest.csv) | Input file sizes and SHA-256 checksums |
| [`results/versions.json`](results/versions.json) | Software versions in the saved modelling run |

## Data and attribution

Source data and guidance are available from the Department for Transport. [Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data) · [Severity recording guidance](https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics)

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
