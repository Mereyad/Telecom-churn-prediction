-- Features from the synthetic monthly billing logs (stage 3).
-- One row per subscriber. All columns start with syn_.

SELECT
    customer_id,
    AVG(charge_kzt)                                              AS syn_charge_avg_kzt,
    AVG(charge_kzt) FILTER (WHERE month = 6)
        / NULLIF(AVG(charge_kzt) FILTER (WHERE month <= 4), 0)   AS syn_charge_last_vs_base,
    COUNT(*) FILTER (WHERE days_late > 0)                        AS syn_late_payments_6m,
    COUNT(*) FILTER (WHERE days_late > 0 AND month >= 4)         AS syn_late_payments_3m,
    MAX(days_late)                                               AS syn_max_days_late,
    1 - SUM(paid_kzt) / NULLIF(SUM(charge_kzt), 0)               AS syn_unpaid_share,
    -- 6 means no late payment in the whole 6 months
    COALESCE(6 - MAX(CASE WHEN days_late > 0 THEN month END), 6) AS syn_months_since_late
FROM billing_monthly
GROUP BY customer_id
