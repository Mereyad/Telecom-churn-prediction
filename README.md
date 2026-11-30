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
10. Streamlit demo and a FastAPI service in Docker, see [app/](app/) and [api/](api/). Done.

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

### Demo app

![Demo](reports/figures/10_demo.png)

```bash
streamlit run app/app.py
```

Pick a subscriber and the app shows their churn risk for next month, whether they should get a call, an SMS or nothing (the stage 8 rule), and the top reasons behind the score. There's also a tab with this month's campaign plan and a "what if" tab where you can change tenure, handset age or usage and see the risk move. The app needs `data/processed/feature_mart.parquet`, so run notebooks 02-05 first.

### API

The trained model is saved as `models/churn_model.txt` (LightGBM text format, so it loads on any machine). After retraining in notebook 06, export it again with `python -m src.scoring`.

```bash
# without Docker
uvicorn api.main:app --reload

# with Docker, from the project root
docker build -f api/Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

Open http://localhost:8000/docs for the interactive docs. `POST /predict` takes a list of subscribers with their features (anything missing is treated as unknown) and returns for each one the churn probability, the action (`call`, `sms` or `none`), the expected profit of that action in KZT and the top 5 reasons. `GET /health` returns the thresholds currently in use.

## What I'd say about the project in short

- A churn model on its own isn't worth much. The useful output is a decision: who to contact, through which channel, and who to leave alone.
- At a realistic churn rate of 2.5% a month, most of the money in a retention campaign is lost on bonuses for people who would have stayed anyway. The model's main value is cutting the list down to about 1% of the base.
- The numbers I'm least sure about are the save rates and how many loyal people take the bonus. That's why the last step before a rollout is a pilot with a control group, not a bigger model.

## Limitations

- The data is from a US operator in the early 2000s. The approach transfers to Kazakhstan, the exact numbers don't.
- Churn rate, margin, save rates and bonus take rate are assumptions in `config/economics.yaml`.
- Monthly logs are synthetic. The model works just as well without them (stage 6), so the conclusions don't depend on them.
- The model predicts who will leave, not who the offer will change. With real pilot data the next step would be an uplift model.

## Folders

```
data/         raw/, synthetic/, processed/ (not in git)
notebooks/    one notebook per stage
src/          code shared between notebooks
sql/          feature queries
config/       economic assumptions
docs/         business problem and conclusions
reports/      figures
models/       trained model (LightGBM text file)
app/          Streamlit demo
api/          FastAPI service and Dockerfile
```

## Ideas for later

- Monthly scoring on Airflow
- Drift monitoring with Evidently
- Deploying the API to a cloud free tier
- An uplift model trained on the pilot data
