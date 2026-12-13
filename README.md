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
