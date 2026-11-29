# 1. Business Problem

## 1.1 Context

**Case.** The project solves a problem for a single company: a hypothetical **"Operator X"**, a mobile operator in Kazakhstan with about 10 million subscribers. Its CRM team wants to find, every month, the subscribers who are about to leave for a competitor and retain them with a personalized offer.

**What counts as churn.** A subscriber leaving for a competitor: porting their number to another operator (MNP) or switching to another operator's SIM card and no longer using ours. The market is saturated: almost every resident already has a SIM card, and number porting takes one day. As a result, a new Operator X subscriber is most often a competitor's churned subscriber, and **retaining an existing customer is cheaper than winning one from a competitor**.

**Market and competitors.** Kazakhstan has many mobile brands, but only three operator groups run their own mobile networks. All other brands belong to these groups. Their public figures are used only as a **benchmark for Operator X's assumptions**:

| Group (owner) | Brands | Mobile subscribers | 2025 revenue | EBITDA margin | Mobile ARPU per month |
|---|---|---|---|---|---|
| Beeline Kazakhstan (VEON) | Beeline, izi | 11.8 M (43% of the market) | KZT 425.6 bn | 50.1% | not disclosed separately |
| Kcell (Kazakhtelecom group) | Kcell, activ | 8.67 M | KZT 262 bn | 40.7% | KZT 1,834 |
| Mobile Telecom-Service (owned by Qatar's Power International Holding since 2025) | Tele2, Altel | over 10 M (company data, 2026) | not disclosed | not disclosed | not disclosed |

Sources: [VEON Integrated Annual Report 2025](https://www.veon.com/integrated-annual-report-2025/), [Tengrinews, 17.04.2026 (in Russian)](https://tengrinews.kz/kazakhstan_news/104-milliarda-tenge-otrasl-Beeline-rasskazali-ejegodnom-597254/), [Kcell press release, 30.03.2026 (KASE)](https://kase.kz/files/emitters/KCEL/kcel_relizs_300326_1.pdf), [Orda.kz on the sale of Tele2/Altel](https://en.orda.kz/kazakhtelecom-completes-sale-of-tele2-and-altel-4567/), [Forbes.kz, 24.02.2026 (in Russian)](https://forbes.kz/articles/tele2altel-posle-prihoda-katarskogo-investora-chto-izmenilos-za-pervyy-god-2a2b1d), [Digital Business, 27.08.2026 (in Russian)](https://digitalbusiness.kz/2026-08-27/kak-tele2-menyaet-tsifrovuyu-zhizn-kazahstantsev/). Tele2/Altel is a private company and does not disclose financials. Operators count subscribers using different methodologies (many people have two SIM cards), so the total exceeds the country's population.

**What ARPU is.** ARPU (Average Revenue Per User) is the average monthly revenue per subscriber: total subscriber revenue divided by the number of subscribers. If an operator earned KZT 2 bn in a month from 1 M subscribers, its ARPU is KZT 2,000. This is the key "price" of a subscriber: when a subscriber leaves, the operator loses roughly one ARPU every month.

**Operator X assumptions.** ARPU of **KZT 2,000 per month** (between the market benchmarks) and churn of **2.5% of the base per month** (operators do not publish it). With a base of 10 M, that is about **250 K churned subscribers per month**, who generated roughly **KZT 500 M in revenue per month**.

All economic parameters are kept in one file, [`config/economics.yaml`](../config/economics.yaml). To recalculate the case for a specific company, replace the values there; no code changes are needed.

## 1.2 Business Question

> Which subscribers should be included in this month's retention campaign to maximize **campaign profit** (retained revenue minus contact and bonus costs)?

The churn model is a tool, not the goal. It ranks subscribers by churn risk, and the decision is then made in money terms: whom to call, whom to send an SMS with a bonus, and whom to leave alone.

## 1.3 ML Problem Statement

- **Unit:** a mobile subscriber.
- **Target:** `Churn` = 1 if the subscriber left during the observation period after the data snapshot (the exact window will be confirmed from the Cell2Cell documentation in stage 2).
- **Task type:** binary classification with probabilistic output (a calibrated probability is required because it enters the profit formula).
- **Features:** service usage (minutes, calls, roaming), network quality (dropped and failed calls), customer care calls, revenue and its trend, tenure, handset, demographics.
- **Monthly dynamics:** synthetic logs of calls, data traffic and payments built from Cell2Cell (stage 3).
- **Constraint:** features use only information available before the prediction date, with no leakage from the future.

**Key data caveat.** The churn share in Cell2Cell (about 29%) is much higher than real monthly churn, because the sample was deliberately enriched with churners. Model probabilities must therefore be **adjusted to the real churn rate** (prior correction) before the economics are calculated; otherwise campaign profit will be heavily overstated.

## 1.4 Metrics

**ML metrics** (model comparison):

| Metric | Why |
|---|---|
| PR-AUC | primary: classes are imbalanced, and quality in the high-risk "tail" matters most |
| ROC-AUC | standard, for comparison with other work |
| Lift@10% and Recall@10% | how many times more churners the top 10% by risk contains than average, and what share of all churners it covers; a campaign is always budget-constrained |
| Brier score and calibration curve | probabilities are used in the profit calculation |

**Business metric** (threshold and campaign size selection): **expected retention campaign profit in KZT**.

## 1.5 Retention Economics Model

Notation and starting assumptions (values come from `config/economics.yaml`; sensitivity to each is tested in stage 8):

| Parameter | Symbol | Value | Comment |
|---|---|---|---|
| ARPU | `ARPU` | KZT 2,000/month | market benchmark, tested over 1,800–3,000 |
| Subscriber revenue margin | `m` | 60% | network costs are mostly fixed, so higher than EBITDA margin; tested over 40–80% |
| Value horizon | `H` | 12 months | conservative |
| Value of a retained subscriber | `V = ARPU · m · H` | ≈ KZT 14,400 | |
| Contact cost | `C` | KZT 250 (agent call) or KZT 5 (SMS/push) | |
| Bonus cost | `B` | KZT 1,000 | a discount or a data package |
| Share of churners retained | `s` | 25% | |
| Share of loyal subscribers who also take the bonus | `a` | 50% | for them the bonus is lost money |

Expected profit from including a subscriber with churn probability `p` in the campaign:

```
profit(p) = p · s · (V − B)  −  (1 − p) · a · B  −  C
```

A subscriber should be included only if `profit(p) > 0`. This gives a **probability threshold set by money, not by 0.5**. Under the assumptions above and with an agent call, the break-even threshold is about p ≈ 0.19.

**Example for 1,000 subscribers** (agent call):

| Who is targeted | Would churn | Retained | Gain from retained | Bonuses to loyal | Contacts | **Total** |
|---|---|---|---|---|---|---|
| Random 1,000 (2.5% churn) | 25 | ≈ 6 | KZT 84 K | −KZT 488 K | −KZT 250 K | **≈ −KZT 650 K** |
| Model top 1,000 (40% precision) | 400 | 100 | KZT 1,340 K | −KZT 300 K | −KZT 250 K | **≈ +KZT 790 K** |

Key business takeaway: **a retention campaign "for everyone" loses money, while the same campaign targeted by the model is profitable.** In stage 8 we build the profit curve by campaign size and find the optimum.

## 1.6 Project Success Criteria

1. The model clearly beats the baseline (logistic regression) on PR-AUC and Lift@10%.
2. A business-friendly list of top churn drivers (SHAP) with concrete actions for each.
3. The economic impact in KZT is calculated, with sensitivity analysis on the assumptions.
4. The project is reproducible: `pip install -r requirements.txt`, download the data, run the notebooks in order.

## 1.7 Limitations

- The data comes from a US operator in the early 2000s, not a Kazakhstan one. We transfer the **approach**, not the specific numbers. Money calculations are done for the hypothetical Operator X with Kazakhstan market parameters.
- Churn rate, margin and campaign response are assumptions. In a real project they come from CRM data and campaign A/B tests.
- The monthly logs are synthetic. They demonstrate work with raw events and SQL, but conclusions about churn drivers rely primarily on the real Cell2Cell features.
- The model shows **who** will churn, not **whom the campaign will actually retain**. The next step in a real company is uplift modeling on A/B test data. This is noted in the conclusions.
