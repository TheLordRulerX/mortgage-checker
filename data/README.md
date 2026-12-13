# Data source and attribution

The local CSV used by this project is the [2022 New Jersey HMDA dataset](https://www.kaggle.com/datasets/shantanusharma/hmda-2022-nj), uploaded by **shantanusharma**. Credit is also due to the **Consumer Financial Protection Bureau (CFPB)** for the Home Mortgage Disclosure Act data.

The project owner checked the dataset's listed license and records it as **Public Domain**. The downloaded CSV is local input data and is excluded from Git.

For field meanings, see the [CFPB HMDA loan application register (LAR) data fields](https://ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields/).

To download the CSV into this directory, run `python -m src.download` from the project root. The script leaves an existing `HMDA 2022 New Jersey.csv` in place.
