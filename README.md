# Mortgage Pre-Application Checker

A locally run educational project that estimates the chance of a recorded mortgage denial for New Jersey home-purchase applications in 2022. The estimate is not a lending decision or lending advice. It describes historical decisions for complete applications and does not estimate repayment risk.

## Data

The project uses the 2022 New Jersey HMDA loan-level dataset from [the Kaggle uploader](https://www.kaggle.com/datasets/shantanusharma/hmda-2022-nj) and the [CFPB HMDA field definitions](https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/). The source CSV is local input data and is not committed to Git.

## Limitations

- One state and one training year.
- No credit score or credit history.
- Complete applications only; required-input filtering removes incomplete records.
- Past lender decisions may contain bias. Removing sensitive fields does not guarantee fairness.
- Form inputs are estimates of the figures the lender would use.
- Educational estimate, not a lending decision.

## Build the report

Install the pinned project requirements, then run the report generator from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m src.make_report
```

The written explanations and screenshot captions are in `reports/report_text.yaml` and can be edited there. Every PNG in `reports/screenshots/` is included; add a non-empty caption under `captions` using each image's filename without `.png`. The generator reads only committed report artifacts, including `reports/sample_row.csv` and the executed notebook figures. It does not load the HMDA source CSV or retrain a model. It stops with a message naming any missing file, YAML key, or empty required text field.

An optional local `reports/report_config.local.yaml` can set `author_names`, `extra_cover_lines`, `date`, `separate_cover_page`, and `max_pages`. This local file is ignored by Git. Without it, the report has no author block or page limit.

The repository link in the report is [mortgage-checker on GitHub](https://github.com/TheLordRulerX/mortgage-checker).
