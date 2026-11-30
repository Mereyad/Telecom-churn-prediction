"""Churn scoring API.

Run locally:   uvicorn api.main:app --reload
Docker:        docker build -f api/Dockerfile -t churn-api .  &&  docker run -p 8000:8000 churn-api
Docs:          http://localhost:8000/docs
"""
from typing import Optional, Union

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.scoring import ChurnScorer

app = FastAPI(title="Churn scoring API", version="1.0")
scorer = ChurnScorer()

EXAMPLE = {
    "customer_id": 3240586,
    "features": {
        "MonthsInService": 11,
        "CurrentEquipmentDays": 320,
        "tenure_near_one_year": 1,
        "handset_near_one_year": 1,
        "MonthlyMinutes": 889,
        "MonthlyRevenue": 124.03,
        "TotalRecurringCharge": 45,
        "OverageMinutes": 367,
        "RoamingCalls": 2.2,
        "PercChangeMinutes": -889,
        "minutes_change_ratio": -1,
        "revenue_change_ratio": -0.6918,
        "recurring_share": 0.3628,
        "revenue_per_minute": 0.1395,
        "OutboundCalls": 32,
        "ReceivedCalls": 176.1,
        "InboundCalls": 5,
        "PeakCallsInOut": 83.3,
        "OffPeakCallsInOut": 86.7,
        "UnansweredCalls": 34.3,
        "ThreewayCalls": 0.3,
        "CallWaitingCalls": 4.7,
        "incoming_share": 0.8462,
        "DroppedCalls": 10.3,
        "BlockedCalls": 2.3,
        "DroppedBlockedCalls": 12.7,
        "drops_per_100_min": 1.4286,
        "CustomerCareCalls": 0.3,
        "RetentionOffersAccepted": 0,
        "MadeCallToRetentionTeam": 0,
        "UniqueSubs": 2,
        "ActiveSubs": 2,
        "CreditRating": 3,
        "AdjustmentsToCreditRating": 0,
        "ReferralsMadeBySubscriber": 0,
        "region": "DEN",
        "Handsets": 1,
        "HandsetRefurbished": 0,
        "HandsetWebCapable": 1,
        "cellphone_user": "Unknown",
        "marital_status": "Unknown",
        "prizm_code": "Other",
        "usage_missing": 0,
        "syn_minutes_last_vs_base": 0.0494,
        "syn_minutes_cv": 0.518,
        "syn_data_gb_avg": 3.922,
        "syn_data_last_vs_base": 0.5267,
        "syn_calls_out_last_vs_base": 0.023,
        "syn_months_almost_silent": 0,
        "syn_charge_last_vs_base": 0.2634,
        "syn_late_payments_6m": 0,
        "syn_late_payments_3m": 0,
        "syn_max_days_late": 0,
        "syn_unpaid_share": 0,
    },
}


class Subscriber(BaseModel):
    customer_id: Optional[Union[int, str]] = None
    features: dict[str, Union[float, int, str, None]] = Field(
        ..., description="Feature name -> value. Anything not given is treated as missing.")


class PredictRequest(BaseModel):
    subscribers: list[Subscriber] = Field(..., min_length=1, max_length=10_000)

    model_config = {"json_schema_extra": {"examples": [{"subscribers": [EXAMPLE]}]}}


class Reason(BaseModel):
    feature: str
    label: str
    value: Union[float, str, None]
    effect: float


class Prediction(BaseModel):
    customer_id: Optional[Union[int, str]]
    churn_probability: float = Field(..., description="Monthly churn probability at Operator X's churn level")
    action: str = Field(..., description="call / sms / none, by the stage 8 rule")
    expected_profit_kzt: float
    reasons: list[Reason]


@app.get("/health")
def health():
    return {"status": "ok", "features": len(scorer.features), "thresholds": scorer.thresholds}


@app.post("/predict", response_model=list[Prediction])
def predict(request: PredictRequest):
    rows = pd.DataFrame([s.features for s in request.subscribers])
    unknown = set(rows.columns) - set(scorer.features)
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown features: {sorted(unknown)}")
    scored = scorer.score(rows)
    return [
        Prediction(customer_id=s.customer_id, churn_probability=r.churn_probability, action=r.action,
                   expected_profit_kzt=r.expected_profit_kzt, reasons=r.reasons)
        for s, r in zip(request.subscribers, scored.itertuples())
    ]
