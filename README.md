# Birmingham Road Collision Severity Classification

Supervised learning project using Department for Transport STATS19 records for Birmingham, 2024–2025. It compares classifiers for serious or fatal versus slight severity among reported injury collisions, using chronological validation.

## Project files

| File | Purpose |
| --- | --- |
| [`CMP6202_Final_Colab.ipynb`](CMP6202_Final_Colab.ipynb) | Notebook for running the analysis in Colab or Jupyter |
| [`analysis.py`](analysis.py) | Local Python entry point |
| [`requirements-local.txt`](requirements-local.txt) | Dependencies for local execution |
| [`data/`](data/) | Four source CSVs and the matching data guide |

## Run in Colab

Extract this project archive. From the extracted directory, create the notebook input archive using the `data/` folder:

```bash
python -m zipfile -c CMP6202_Final.zip data
```

Place `CMP6202_Final.zip` directly in Google Drive → My Drive. Open the notebook in Colab, choose **Runtime → Run all**, and authorise Drive access. To upload the input directly to Colab, set `USE_GOOGLE_DRIVE = False` in the setup cell. Use the libraries supplied by Colab.

> [!WARNING]
> With Drive enabled, the final cell replaces any existing `CMP6202_Final_Results.zip` in My Drive. Back up an existing copy before running.

## Run locally

From the extracted project directory, open a terminal. The commands below use Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe analysis.py
```

On macOS or Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` for the last two commands. The analysis writes to `results/` and exports a results ZIP to the parent directory. Move existing results before a clean run. Local and Colab dependency versions can produce different numerical results.

## Data attribution

Data source: [Department for Transport, Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). See the [severity recording guidance](https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics) for context. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
