# DataPilot

A Streamlit analytics and decision-support workspace. Upload a CSV or Excel file, check its quality, understand what it contains, clean it, build and test predictive models, and export a report. It works from your columns; no fixed names are required.

## Install and run (Windows)

1. Install Python 3.11, 3.12 or 3.13 from python.org (tick **Add to PATH**).
2. Extract the ZIP and open the folder.
3. Run `setup_windows.bat` once.
4. Run `run_windows.bat`. The app opens at `http://localhost:8501`.

macOS / Linux: `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && streamlit run app.py`

## Usage

1. **Upload** a file in the sidebar, or pick a sample. For Excel, choose the worksheet.
2. **Check** it: Overview, Data Quality, Column Explorer, Relationships, Insights, Smart Recommendations.
3. **Clean** (optional) in Data Cleaning Studio. A *Data to analyse* switch then appears in the sidebar. Your upload is never modified.
4. **Understand**: Dataset Understanding shows the domain, column roles, metrics and suggested charts. Correct the domain if it is wrong.
5. **Model**: Predictive Modelling checks suitability, then you pick a target and inputs, train, review and predict.
6. **Report**: Final Report builds PDF, Excel, CSV (ZIP) and TXT.

Uploading another file (or **Start over**) clears the previous results.

## Features

| Phase | What it does |
|---|---|
| 1 Automated EDA | Profile, data quality, column explorer, correlations |
| 2 Insights | Rule-based observations and insights report |
| 3 Cleaning | Duplicates, missing values, optional IQR capping, CSV/Excel export, EDA report |
| 4 Recommendations | Prioritised, evidence-linked actions |
| 5 Understanding | Domain detection with confidence and override, column roles with reasons, KPI discovery, chart recommendations with previews, exportable report |
| 6 Modelling | Suitability check, leakage screen, classification and regression, model comparison, permutation importance, prediction form, model export |
| 7 Reporting | Combined report, UI improvements, deployment files |

### How modelling stays honest
- Imputation, scaling and encoding are inside a scikit-learn pipeline and learn from training rows only.
- Exact duplicate rows are removed before splitting.
- Identifiers, free text and columns that nearly reveal the target are excluded by default.
- Splits are stratified for classification, with optional time-ordered or grouped splits.
- The best model is chosen by cross-validation on training rows, not on the test set.
- Every run is compared with a naive baseline, and a model that does not beat it is labelled *not useful*.

### Using an exported model
    python predict_with_model.py model.joblib new_rows.csv predictions.csv
Run it from this folder (the model needs the `datapilot` package) with similar library versions. Only load model files you trust.

## Architecture

    app.py                  upload, navigation, caching, page routing
    datapilot/core.py       Phase 1-4 logic
    datapilot/typing_utils  recognises text dates and numbers
    datapilot/understanding Phase 5 rules
    datapilot/charts.py     chart specs -> Plotly (app) and Matplotlib (PDF)
    datapilot/ml.py         Phase 6, no Streamlit dependency
    datapilot/reporting.py  PDF / Excel / CSV / TXT
    datapilot/safety.py     spreadsheet-formula and text sanitising
    datapilot/style.py      theme
    datapilot/ui/           page functions (classic = Phases 1-4)

## Changes to Phase 1-4
The analysis logic was moved out of `app.py` without changing its results on the sample dataset. Deliberate changes:
- Fixed the invisible sidebar file name and worksheet selector.
- Fixed the "Missing cells" metric appearing in the wrong column of Cleaning Studio.
- Uploaded text is escaped in insight cards, and stored as text (not formulas) in Excel exports.
- Semicolon- and tab-separated CSV files are now read correctly.
- The cleaned copy can be analysed by other pages, and is cleared when the dataset changes.

## Technology
Python, Streamlit, pandas, NumPy, Plotly, scikit-learn, joblib, ReportLab, Matplotlib, openpyxl, xlrd.

## Testing
    pip install -r requirements-dev.txt
    python -m pytest
See [TEST_RESULTS.md](TEST_RESULTS.md). Deployment: [DEPLOYMENT.md](DEPLOYMENT.md). Sample data is synthetic (`python scripts/make_sample_data.py`).

## Limitations
- Domain, roles and KPIs are keyword and value heuristics, mainly English. Confidence is not a probability. Only the domain can be corrected by hand.
- The leakage screen checks one column at a time. It cannot know that a column is recorded after the outcome (for example, `Profit` when predicting `Sales`). Review the input list.
- "Time-ordered" tests on later rows. It is not lag-based time-series forecasting.
- No hyperparameter tuning. Training samples at most 20,000 rows.
- Model scores for classes are not calibrated probabilities, and importance is not causation.
- PDF reports may not show some scripts, including Devanagari, Tamil and Chinese. Excel and CSV exports keep them.
- PDF tables are shortened; the Excel export holds them in full (its Data sheet is capped at 100,000 rows).
- Uploads are limited to 50 MB and are processed in memory. There is no user login.
