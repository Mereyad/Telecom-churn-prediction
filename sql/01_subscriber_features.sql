-- Features from the real Cell2Cell snapshot.
-- One row per subscriber. Input table: subs (data/processed/cell2cell_clean.parquet).

SELECT
    CustomerID AS customer_id,
    Churn      AS churn,

    -- tenure and handset
    MonthsInService,
    CurrentEquipmentDays,
    ROUND(CurrentEquipmentDays / 30.4, 1)                         AS handset_age_months,
    CASE WHEN MonthsInService BETWEEN 10 AND 13 THEN 1 ELSE 0 END AS tenure_near_one_year,
    CASE WHEN CurrentEquipmentDays BETWEEN 300 AND 390 THEN 1 ELSE 0 END AS handset_near_one_year,

    -- usage level and trend
    -- PercChange* columns are absolute changes, so I divide them by the level (see stage 3)
    MonthlyMinutes,
    MonthlyRevenue,
    TotalRecurringCharge,
    OverageMinutes,
    RoamingCalls,
    PercChangeMinutes,
    PercChangeRevenues,
    PercChangeMinutes  / NULLIF(MonthlyMinutes, 0)  AS minutes_change_ratio,
    PercChangeRevenues / NULLIF(MonthlyRevenue, 0)  AS revenue_change_ratio,
    OverageMinutes     / NULLIF(MonthlyMinutes, 0)  AS overage_share,
    TotalRecurringCharge / NULLIF(MonthlyRevenue, 0) AS recurring_share,
    MonthlyRevenue     / NULLIF(MonthlyMinutes, 0)  AS revenue_per_minute,

    -- calls
    OutboundCalls,
    ReceivedCalls,
    InboundCalls,
    PeakCallsInOut,
    OffPeakCallsInOut,
    UnansweredCalls,
    ThreewayCalls,
    CallWaitingCalls,
    ReceivedCalls / NULLIF(ReceivedCalls + OutboundCalls, 0) AS incoming_share,

    -- network quality, per 100 minutes so heavy users don't look worse (stage 4)
    DroppedCalls,
    BlockedCalls,
    DroppedBlockedCalls,
    DroppedBlockedCalls / NULLIF(MonthlyMinutes, 0) * 100 AS drops_per_100_min,

    -- care and retention
    CustomerCareCalls,
    CustomerCareCalls / NULLIF(MonthlyMinutes, 0) * 100   AS care_calls_per_100_min,
    RetentionCalls,
    RetentionOffersAccepted,
    MadeCallToRetentionTeam,

    -- account
    UniqueSubs,
    ActiveSubs,
    CreditRating,
    AdjustmentsToCreditRating,
    ReferralsMadeBySubscriber,
    LEFT(CAST(ServiceArea AS VARCHAR), 3) AS region,

    -- handset
    Handsets,
    HandsetModels,
    HandsetPrice,
    HandsetRefurbished,
    HandsetWebCapable,

    -- a few household fields; stage 4 showed demographics are weak, so I keep only these
    AgeHH1,
    IncomeGroup,
    CAST(CellphoneUser AS VARCHAR) AS cellphone_user,
    CAST(MaritalStatus AS VARCHAR) AS marital_status,
    CAST(PrizmCode AS VARCHAR)     AS prizm_code,

    UsageMissing AS usage_missing
FROM subs
