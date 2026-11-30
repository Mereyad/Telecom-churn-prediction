# Telecom churn prediction

I'm building a churn model for a mobile operator and then using it to decide who should get a retention offer. The goal isn't just a good AUC, it's to show how much money a targeted retention campaign can save compared to sending offers to everyone.

The case is a made-up "Operator X" in Kazakhstan with about 10 M subscribers. I picked Kazakhstan because that's the market I want to work in. Real operators don't publish subscriber-level data, so the model is trained on Cell2Cell, a public dataset from a US mobile operator (~51 K subscribers with a churn label). The money part uses Kazakhstan numbers (ARPU 2,000 KZT a month). All the assumptions are in `config/economics.yaml`, so they're easy to change.

## Results

- Model: LightGBM, ROC-AUC 0.69 and PR-AUC 0.48 on the test set (logistic regression: 0.66 and 0.44). The 10% riskiest subscribers contain twice as many churners as average.
- Main churn drivers: handset age (risk jumps once the phone is ~10 months old), falling usage, tenure (churn peaks at months 11-12), bills made up mostly of extra charges, and bad network (more than ~2 dropped calls per 100 minutes).
- Campaign: after adjusting the probabilities to Operator X's real churn of 2.5% a month, a call with the 1,000 KZT bonus pays off above ~18% churn risk, an SMS with the bonus from ~13% to ~18%, and everyone below 13% is left alone. That's about 15 K calls and 95 K SMS a month, roughly 1% of a 10 M base, with about +12 M KZT expected profit a month. Checked against real labels it's +7 M with a 95% interval from -2 to +16 M, so it's a modest result and worth a pilot first.
- Without the model the same bonus loses money: sent to everyone by SMS it would cost about 4 bn KZT a month.
- Pilot before rollout: 2 months, a random 20% control group inside the people the model selects, churn within 60 days as the metric. A channel goes to the whole base only if the lower bound of its profit interval is above zero. The simulation shows calls are easy to prove, SMS is close to break-even and needs the full 2 months.
- Also from the data: churn peaks at months 11-12 of tenure, so a tenure-based loyalty bonus is worth testing in the future.

## Plan

1. Business problem and metrics in KZT, see [docs/01_business_problem.md](docs/01_business_problem.md). Done.
2. Loading the data, describing the columns, quality checks, see [notebooks/02_data_overview.ipynb](notebooks/02_data_overview.ipynb). Done.
3. Synthetic monthly logs of calls, data and payments in KZT, see [notebooks/03_synthetic_logs.ipynb](notebooks/03_synthetic_logs.ipynb). Done.
4. EDA: who churns and why, see [notebooks/04_eda_who_churns.ipynb](notebooks/04_eda_who_churns.ipynb). Done.
5. Feature table in SQL (DuckDB), see [sql/](sql/) and [notebooks/05_feature_mart.ipynb](notebooks/05_feature_mart.ipynb). Done.
6. Models: logistic regression as a baseline, then LightGBM and CatBoost, tuned with Optuna, see [notebooks/06_models.ipynb](notebooks/06_models.ipynb). Done.
7. Churn drivers with SHAP, see [notebooks/07_shap_drivers.ipynb](notebooks/07_shap_drivers.ipynb). Done.
8. Campaign economics: who to contact and how much it earns, see [notebooks/08_campaign_economics.ipynb](notebooks/08_campaign_economics.ipynb). Done.
9. A/B test design for a pilot of the campaign, with a simulation, see [notebooks/09_ab_test.ipynb](notebooks/09_ab_test.ipynb). Done.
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
