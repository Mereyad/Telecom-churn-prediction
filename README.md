# Telecom Customer Churn Prediction

**Case:** a hypothetical "Operator X", a mobile operator in Kazakhstan (~10 M subscribers). **Goal:** identify subscribers likely to leave for a competitor (including via number porting) and choose whom to include in a retention campaign so that it delivers maximum profit in KZT.

**Data:** Cell2Cell, about 51 K subscribers of a US mobile operator with a churn label ([how to download](data/README.md)). Money is calculated for Operator X using Kazakhstan market parameters (ARPU KZT 2,000). All economic assumptions live in [`config/economics.yaml`](config/economics.yaml) and can easily be replaced with a specific company's figures.

## Key Result

_To be filled in after stage 7: optimal campaign size, profit in KZT, top churn drivers._

## Stages

| # | Stage | Tools | Status |
|---|---|---|---|
| 1 | [Business problem and metrics in KZT](docs/01_business_problem.md) | | ✅ |
| 2 | Cell2Cell data: loading, description, quality checks | pandas | ⏳ |
| 3 | Synthetic layer: monthly calls, data traffic and payments in KZT | numpy, DuckDB | ⏳ |
| 4 | EDA: who churns and why | SQL, pandas, plotly | ⏳ |
| 5 | Feature mart (usage trends, payment discipline) | SQL (DuckDB) | ⏳ |
| 6 | Models: baseline, LightGBM, CatBoost, hyperparameter tuning | scikit-learn, Optuna | ⏳ |
| 7 | Interpretation: churn drivers | SHAP | ⏳ |
| 8 | Economic impact of the retention campaign | pandas | ⏳ |
| 9 | Campaign A/B test: design and simulation | scipy, statsmodels | ⏳ |
| 10 | Demo, model API and final conclusions | Streamlit, FastAPI, Docker | ⏳ |

**Also in scope:** a FastAPI model API in a Docker container in stage 10. Statistics (calibration, confidence intervals, tests) are used throughout all stages.

## Possible Improvements

- Monthly scoring pipeline on Airflow.
- Data drift and model quality monitoring (Evidently).
- API deployment to the cloud (GCP or AWS free tier).
- Review of arXiv papers on churn and uplift modeling.
- Uplift model trained on data from a real campaign A/B test.

## Data

- **Cell2Cell** (real mobile operator data, ~51 K subscribers with a churn label): the foundation of the project, [how to download](data/README.md).
- **Synthetic monthly logs** of calls, data traffic and payments over 6 months. Such logs are not publicly available, so they are generated from Cell2Cell aggregates (minutes, revenue, change in usage, dropped calls, customer care calls). The generator does not use the churn label directly, so the model cannot "learn the generator". All results on this layer are marked as obtained on synthetic data.

## Project Structure

```
├── data/            raw/, synthetic/, processed/ (data is not in git)
├── sql/             SQL queries for the feature mart
├── config/          economics.yaml: ARPU, churn, margin and campaign parameters
├── docs/            business problem and conclusions
├── notebooks/       notebooks by stage
├── src/             reusable code
├── reports/figures/ charts
├── app/             Streamlit demo
├── api/             FastAPI service and Dockerfile
└── requirements.txt
```

## How to Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the data into data/raw/ (see data/README.md)
jupyter notebook notebooks/
```
