# Test results (29 December 2026)

## Automated tests: 31 passed
| Environment | Result |
|---|---|
| Python 3.13, latest libraries (pandas 3.0, Streamlit 1.69, scikit-learn 1.9) | 31 passed |
| Python 3.11, minimum versions in requirements.txt | 31 passed |
| Python 3.12, fresh install | 31 passed |

Covered: cleaning leaves the original intact; domain detection; refusal of unsuitable data; leakage exclusion; model export round trip; time split; export files; every page and the full clean-train-predict-report flow on four datasets; clearing results when the dataset changes.

## Other checks
- Phase 1-4 function outputs (findings, recommendations for three targets, EDA report, action plan, cleaning result) are identical to the original app on the student dataset.
- 14 unusual files (empty, header only, one row, all missing, Latin-1, semicolon, infinities, Unicode, HTML and formula text, 60 columns, booleans, constants) produced no page crashes; empty ones show a message.
- Screens checked in a Chromium browser at desktop and phone widths, and the PDF report was inspected page by page.

## Example model results (random split, seed 42)
| Data and target | Test result | Verdict |
|---|---|---|
| Student: Final_Exam_Score, leaked band excluded | R² 0.51, MAE 5.1 (average baseline 7.6) | moderate |
| Student: Performance_Band, leaked score excluded | macro F1 0.53 | weak |
| HR: Attrition | macro F1 0.71 (baseline 0.44) | moderate |

With the leaked column left in, Performance_Band scored a meaningless 100%.

## Not tested
- The `.bat` files and the app on an actual Windows machine.
- A live cloud deployment.
- Files near the 50 MB limit and legacy `.xls` files.
