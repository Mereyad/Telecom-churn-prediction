# Data

Dataset: **Cell2Cell**, data from a US mobile operator (Teradata Center for CRM, Duke University), published on Kaggle.

How to get it:
1. Open the "Telecom churn (cell2cell)" dataset on Kaggle (author: jpacse).
2. Download the archive and put `cell2celltrain.csv` and `cell2cellholdout.csv` into the `data/raw/` folder.
3. Do not commit the CSV files to git (they are listed in `.gitignore`).

`cell2celltrain.csv`: about 51 K subscribers with a `Churn` label (Yes/No). This is the file the project uses.
`cell2cellholdout.csv`: about 20 K subscribers; its churn labels are empty.

`synthetic/` is filled by `notebooks/03_synthetic_logs.ipynb`: `usage_monthly.parquet` and `billing_monthly.parquet`, 6 months per subscriber. It's generated, not real data.
