# 1. Business problem

## Context

The case is a made-up mobile operator in Kazakhstan, "Operator X", with about 10 M subscribers. Its CRM team wants to find, every month, the subscribers who are about to leave for a competitor and try to keep them with an offer.

By churn I mean a subscriber leaving for a competitor: either porting the number (MNP) or moving to another operator's SIM and not using ours anymore. The market is saturated, almost everyone already has a SIM card, and porting a number takes a day. So most new subscribers are people who left a competitor, and keeping an existing customer is cheaper than winning one back.

### Market

There are a lot of mobile brands in Kazakhstan, but only three groups have their own networks. I use their public numbers only as a reference for Operator X's assumptions.

| Group (owner) | Brands | Mobile subscribers | 2025 revenue | EBITDA margin | Mobile ARPU per month |
|---|---|---|---|---|---|
| Beeline Kazakhstan (VEON) | Beeline, izi | 11.8 M (43% of the market) | KZT 425.6 bn | 50.1% | not disclosed |
| Kcell (Kazakhtelecom group) | Kcell, activ | 8.67 M | KZT 262 bn | 40.7% | KZT 1,834 |
| Mobile Telecom-Service (Power International Holding, Qatar, since 2025) | Tele2, Altel | 10 M+ (company data, 2026) | not disclosed | not disclosed | not disclosed |

Sources: [VEON Integrated Annual Report 2025](https://www.veon.com/integrated-annual-report-2025/), [Tengrinews, 17.04.2026 (RU)](https://tengrinews.kz/kazakhstan_news/104-milliarda-tenge-otrasl-Beeline-rasskazali-ejegodnom-597254/), [Kcell press release, 30.03.2026 (KASE)](https://kase.kz/files/emitters/KCEL/kcel_relizs_300326_1.pdf), [Orda.kz on the Tele2/Altel sale](https://en.orda.kz/kazakhtelecom-completes-sale-of-tele2-and-altel-4567/), [Forbes.kz, 24.02.2026 (RU)](https://forbes.kz/articles/tele2altel-posle-prihoda-katarskogo-investora-chto-izmenilos-za-pervyy-god-2a2b1d), [Digital Business, 27.08.2026 (RU)](https://digitalbusiness.kz/2026-08-27/kak-tele2-menyaet-tsifrovuyu-zhizn-kazahstantsev/).

Tele2/Altel is private and doesn't publish financials. Operators also count subscribers differently and many people have two SIMs, so the total is bigger than the population.

### Assumptions for Operator X

ARPU (average monthly revenue per subscriber) is 2,000 KZT, somewhere between the numbers above. When someone leaves, the operator loses about one ARPU every month after that.

Monthly churn is 2.5% of the base. Operators don't publish this, so it's my assumption. With 10 M subscribers that's around 250 K people leaving per month, about 500 M KZT of monthly revenue.

All of these numbers live in [`config/economics.yaml`](../config/economics.yaml). If someone wants to rerun it with real company figures, they only need to change that file.

## Business question

Which subscribers should go into this month's retention campaign so that the campaign makes the most profit (revenue we keep minus the cost of contacts and bonuses)?

The model itself isn't the goal. It ranks subscribers by churn risk, and then the decision is made in money: who gets a call, who gets an SMS with a bonus, and who is left alone.

## ML problem

- One row = one subscriber.
- Target: `Churn` = 1 if the subscriber left 31–60 days after the snapshot (this is how Cell2Cell defines it).
- Binary classification. I need a calibrated probability, not just a ranking, because the probability goes into the profit formula.
- Features: usage (minutes, calls, roaming), network quality (dropped and blocked calls), care calls, revenue and how it changed, tenure, handset, demographics. Plus synthetic monthly logs from stage 3.
- Only information known before the prediction date, nothing from the future.

One important thing about the data: about 29% of Cell2Cell subscribers churned, way more than a real 2.5% per month, because the sample was built with extra churners. So before doing the money calculation I have to adjust the probabilities to the real churn rate, otherwise the profit will look much better than it really is.

## Metrics

For comparing models:

- PR-AUC, the main one. The classes are imbalanced, and what matters is how good the top of the list is.
- ROC-AUC, mostly so it can be compared with other work.
- Lift@10% and Recall@10%: how many more churners are in the top 10% than on average, and what share of all churners they cover. A campaign always has a budget, so the top of the list is what gets used.
- Brier score and a calibration curve, since the probabilities go into the profit formula.

For the business side: expected campaign profit in KZT. This is what picks the threshold and the campaign size.

## Economics

Values from `config/economics.yaml`. In stage 8 I check how sensitive the result is to each of them.

| Parameter | Symbol | Value | Note |
|---|---|---|---|
| ARPU | `ARPU` | 2,000 KZT/month | checked from 1,800 to 3,000 |
| Margin on subscriber revenue | `m` | 60% | higher than EBITDA margin because network costs are mostly fixed; checked from 40% to 80% |
| How long a kept subscriber is worth counting | `H` | 12 months | on the safe side |
| Value of a kept subscriber | `V = ARPU · m · H` | ≈ 14,400 KZT | |
| Contact cost | `C` | 250 KZT (call center) or 5 KZT (SMS/push) | |
| Bonus cost | `B` | 1,000 KZT | discount or data package |
| Share of churners we manage to keep | `s` | 25% | |
| Share of loyal subscribers who also take the bonus | `a` | 50% | for them the bonus is just a loss |

Expected profit from adding a subscriber with churn probability `p` to the campaign:

```
profit(p) = p · s · (V − B)  −  (1 − p) · a · B  −  C
```

It only makes sense to contact someone if `profit(p) > 0`. So the threshold comes from money and not from 0.5. With these numbers and a call-center contact it's about p ≈ 0.19.

Example for 1,000 subscribers, call-center contact:

| Who gets the offer | Would churn | Kept | Gain from kept | Bonuses to loyal | Contacts | Total |
|---|---|---|---|---|---|---|
| Random 1,000 (2.5% churn) | 25 | ≈ 6 | 84 K | −488 K | −250 K | ≈ −650 K KZT |
| Top 1,000 by the model (40% precision) | 400 | 100 | 1,340 K | −300 K | −250 K | ≈ +790 K KZT |

So the same campaign loses money when it's sent to everyone and makes money when the model picks who gets it. In stage 8 I build the profit curve by campaign size and find the best size.

Note after stage 8: 40% precision was too optimistic. At a real 2.5% monthly churn the model's riskiest subscribers churn at 13-26%, so with these assumptions only a small campaign (about 1% of the base) pays off. The real numbers and what changes them are in [notebooks/08_campaign_economics.ipynb](../notebooks/08_campaign_economics.ipynb).

## What I count as success

1. The model is clearly better than logistic regression on PR-AUC and Lift@10%.
2. A list of main churn drivers (SHAP) that a business person can read, with an action for each.
3. Campaign effect in KZT, with a sensitivity check on the assumptions.
4. Anyone can reproduce it: install requirements, download the data, run the notebooks in order.

## Limitations

- The data is from a US operator in the early 2000s, not from Kazakhstan. What carries over is the approach, not the exact numbers. The money is calculated for Operator X with Kazakhstan parameters.
- Churn rate, margin and campaign response are assumptions. In a real company they would come from CRM data and past A/B tests.
- The monthly logs are synthetic. They're there to show work with raw events and SQL, but the conclusions about churn drivers are based mainly on the real Cell2Cell features.
- The model tells who is likely to leave, not who the campaign will actually keep. In a real company the next step would be an uplift model trained on A/B test data.
