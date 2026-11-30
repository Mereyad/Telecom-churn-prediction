# Telecom churn prediction

I'm building a churn model for a mobile operator and then using it to decide who should get a retention offer. The goal isn't just a good AUC, it's to show how much money a targeted retention campaign can save compared to sending offers to everyone.

The case is a made-up "Operator X" in Kazakhstan with about 10 M subscribers. I picked Kazakhstan because that's the market I want to work in. Real operators don't publish subscriber-level data, so the model is trained on Cell2Cell, a public dataset from a US mobile operator (~51 K subscribers with a churn label). The money part uses Kazakhstan numbers (ARPU 2,000 KZT a month). All the assumptions are in `config/economics.yaml`, so they're easy to change.

## Results

Not done yet. I'll add the campaign size, profit in KZT and main churn drivers here after stage 8.

## Plan

1. Business problem and metrics in KZT, see [docs/01_business_problem.md](docs/01_business_problem.md). Done.
2. Loading the data, describing the columns, quality checks, see [notebooks/02_data_overview.ipynb](notebooks/02_data_overview.ipynb). Done.
3. Synthetic monthly logs of calls, data and payments in KZT, see [notebooks/03_synthetic_logs.ipynb](notebooks/03_synthetic_logs.ipynb). Done.
4. EDA: who churns and why, see [notebooks/04_eda_who_churns.ipynb](notebooks/04_eda_who_churns.ipynb). Done.
5. Feature table in SQL (DuckDB), see [sql/](sql/) and [notebooks/05_feature_mart.ipynb](notebooks/05_feature_mart.ipynb). Done.
6. Models: logistic regression as a baseline, then LightGBM and CatBoost, tuned with Optuna, see [notebooks/06_models.ipynb](notebooks/06_models.ipynb). Done.
7. Churn drivers with SHAP, see [notebooks/07_shap_drivers.ipynb](notebooks/07_shap_drivers.ipynb). Done.
8. Campaign economics: who to contact and how much it earns.
9. A/B test design for the campaign, with a simulation.
10. Streamlit demo and a FastAPI service in Docker.

## About the synthetic data

Cell2Cell only has one row per subscriber, but a real operator has monthly logs. I couldn't find public logs like that, so in stage 3 I generate 6 months of calls, data and payments from the Cell2Cell numbers (minutes, revenue, usage change, dropped calls, care calls). The generator doesn't look at the churn label, so the model can't just learn it back. Anything based on these logs is marked as synthetic.

## Data

Cell2Cell from Kaggle. How to download it is in [data/README.md](data/README.md). The CSV files aren't in the repo.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Put the CSV files into `data/raw/` first. Notebooks are numbered by stage and should be run in order.

## Folders

```
data/         raw/, synthetic/, processed/ (not in git)
notebooks/    one notebook per stage
src/          code shared between notebooks
sql/          feature queries
config/       economic assumptions
docs/         business problem and conclusions
reports/      figures
app/          Streamlit demo
api/          FastAPI service
```

## Ideas for later

- Monthly scoring on Airflow
- Drift monitoring with Evidently
- Deploying the API to a cloud free tier
- An uplift model, if I ever get data from a real campaign
