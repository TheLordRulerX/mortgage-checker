# Mortgage Pre-Application Checker: Full Plan (final decisions)

Dated 13 December 2026. This replaces `PROJECT_PLAN.md` and the old roadmap. No project code has been written yet.

## 1. Product
A locally run app. A user enters a planned home purchase and sees an estimated chance of denial, what moves the model's estimate, what changes when inputs change, and a chart of denial rate by DTI band.

**Target:** recorded denial (`action_taken` 3) versus origination (1) or approval not accepted (2), New Jersey home purchases, 2022. Withdrawn, incomplete, purchased and preapproval records are excluded. It is not repayment risk and not lending advice.

**Prediction moment:** before applying. HMDA's DTI, income and property value are the figures the lender relied on. The user only estimates them, so the app says: "If the lender arrives at these figures, this is the estimate."

## 2. Scope
- **In:** Python, Jupyter, scikit-learn, LightGBM, SHAP, FastAPI, Streamlit, pytest, GitHub with Actions.
- **Offline:** the app runs on your own computer. Internet is needed only for setup and data downloads.
- **Out:** paid or online hosting, database, logins, deep learning, Kubernetes. Docker is optional at the end. Free hosting tiers may exist, so you can revisit this later.

## 3. Data
- Source: [HMDA 2022 NJ on Kaggle](https://www.kaggle.com/datasets/shantanusharma/hmda-2022-nj). Public domain as you checked it. Credit the uploader and HMDA.
- [Field definitions](https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/).
- Full file: 413,825 rows, 99 columns, about 156 MB, 480 identical rows. Never commit it.

### Filters
| Step | Rule |
|---|---|
| Decisions | `action_taken` in 1, 2, 3 |
| Purchase | `loan_purpose` = 1 |
| Lives there | `occupancy_type` = 1 |
| Ordinary loan | `open-end_line_of_credit` = 2, `business_or_commercial_purpose` = 2, `reverse_mortgage` = 2 |
| Size | `total_units` in "1" to "4" (read as text) |
| Required inputs | DTI, income, property value, loan term, loan amount all present |
| Valid income | income > 0 |

- After the first five rows of the table: **101,203 rows, 10.3% denied**.
- Final modeling set: **98,803 rows, 9.7% denied**.
- The required-input rules remove 2,400 rows, 38.5% of them denied. This is deliberate, because the app requires these fields and blanks may reveal how far an application got. It also means the model describes complete applications only. State this in the README.
- Keep identical rows: with no ID, they may be separate applications. Keep identical feature rows in the same split.
- Keep large incomes. Report them in the data exploration.

## 4. Features (training, API and form are identical)
| Model feature | Form input | Handling |
|---|---|---|
| `loan_amount` | Dollars | Round to HMDA midpoint: floor(x/10000)*10000+5000 |
| `property_value` | Dollars | Same rounding |
| `ltv` | Not asked | Rounded loan amount / rounded property value |
| `income` | Yearly dollars | Data is in thousands; app divides by 1000 |
| `dti_band` | Selector | Ordered 0–6 |
| `loan_term` | Months | Numeric |
| `loan_type` | Conventional, FHA, VA, USDA | Category 1–4 |
| `lien_status` | First or second lien | Category 1–2 |
| `construction_method` | Site-built or manufactured | Category 1–2 |
| `total_units` | 1–4 | Numeric |

DTI bands: `<20%`, `20%-<30%`, `30%-<36%`, `36–42%`, `43–49%`, `50%-60%`, `>60%`. The two middle groups combine exact values and are our choice.

One function in `src/features.py` does all of this for both training and the API.

**Never use:** interest rate, rate spread, loan costs, points, fees, credits, other pricing fields, denial reasons, purchaser type, `action_taken` itself.
**Audit only, never features:** race, ethnicity, sex, age. **Excluded:** census tract and neighborhood fields, lender ID.

## 5. Modeling
1. Split 70% train, 15% validation, 15% test, stratified, grouped on identical feature rows, seed 42. Save the row indices.
2. Compare a dummy baseline, Logistic Regression, Random Forest and LightGBM with the same 5 folds on train. No class weights or resampling, so probabilities stay meaningful.
3. Metrics: PR AUC (primary), ROC AUC, Brier score, calibration curve. Confusion matrix at the chosen threshold.
4. Tune only the best one or two, with a small documented random search (about 25 tries each).
5. Optional blend: average the best and the most different strong model. Keep it only if PR AUC improves in most folds and Brier is no worse.
6. Calibration: compare uncalibrated with sigmoid and isotonic (cross-validated on train). Judge on validation.
7. Threshold: the highest-precision threshold that still catches at least 70% of denials on validation. The 70% is a project choice for an early warning tool.
8. Test set: evaluate once, after everything above is frozen.
9. Leakage demo: a separate experiment that adds interest rate and its missingness, labeled as invalid. It uses train and validation only.
10. Fairness: error rates (false positive, false negative), calibration and row counts by race, ethnicity, sex and age. Mark small groups.
11. SHAP: explain the uncalibrated selected model and say so in the app. It describes the model, not causes. If a blend wins, explain its tree member and label it.

### Early baseline (for comparison only)
Scikit-learn HistGradientBoosting, 80/20, 101,203 rows, DTI as midpoints. These will not match the new run.

| Features | ROC AUC | PR AUC |
|---|---|---|
| Basics | 0.695 | 0.335 |
| + DTI | 0.764 | 0.506 |
| + property value and loan-to-value | 0.786 | 0.545 |

## 6. Repository
```text
mortgage-checker/
├── README.md  .gitignore  requirements.txt
├── data/README.md          # CSV goes here, ignored by Git
├── src/  __init__.py  download.py  data.py  features.py  predict.py  evaluate_year.py
├── notebooks/01_modeling.ipynb   # EDA, training, evaluation; saves the model
├── models/  model.joblib  metadata.json
├── reports/  figures/  metrics.csv  dti_rates.csv  fairness.csv  model_card.md
├── api/main.py             # /health, /metadata, /predict
├── frontend/app.py         # calls the API
├── tests/
└── .github/workflows/tests.yml
```
The notebook is the training path and must run top to bottom. Tests use small made-up rows, so GitHub Actions needs no dataset. Commit the model if it is under 100 MB. Only load model files you made yourself.

## 7. Phases and exit checks
| Phase | Done when |
|---|---|
| 0 Setup | Environment works, repo on GitHub |
| 1 Data | Counts match section 3 |
| 2 Features | Tests pass |
| 3 Modeling | Notebook runs from a clean restart; model saved |
| 4 API | Valid requests predict; bad ones are rejected |
| 5 App | Form, result, SHAP, what-if and chart work offline |
| 6 Publish | A fresh clone works from the README |
| 7 Later year | 2023 or 2024 results reported |

## 8. Later-year test (last)
Download New Jersey 2023 or 2024 from the [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/). Check column formats, apply the same code and filters, and score with the frozen model and threshold. No retraining, recalibration or threshold change. Report PR AUC, ROC AUC, Brier, denial rate and recall beside the 2022 test.

## 9. README limitations
- One state, one training year.
- No credit score or credit history.
- Complete applications only.
- Past lender decisions may contain bias; removing sensitive fields does not guarantee fairness.
- Inputs are your estimates of lender figures.
- Educational estimate, not a lending decision.
