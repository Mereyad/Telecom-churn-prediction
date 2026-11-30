-- Features from the synthetic monthly usage logs (stage 3).
-- One row per subscriber. Month 6 is the latest month.
-- All columns start with syn_ so it's always clear they come from synthetic data.

WITH m AS (
    SELECT
        customer_id,
        AVG(voice_minutes) FILTER (WHERE month <= 4) AS minutes_base,
        AVG(voice_minutes) FILTER (WHERE month = 6)  AS minutes_last,
        AVG(voice_minutes) FILTER (WHERE month >= 5) AS minutes_last2,
        AVG(data_mb)       FILTER (WHERE month <= 4) AS data_base,
        AVG(data_mb)       FILTER (WHERE month = 6)  AS data_last,
        AVG(calls_out)     FILTER (WHERE month <= 4) AS calls_out_base,
        AVG(calls_out)     FILTER (WHERE month = 6)  AS calls_out_last,
        REGR_SLOPE(voice_minutes, month)             AS minutes_slope,
        STDDEV_SAMP(voice_minutes) / NULLIF(AVG(voice_minutes), 0) AS minutes_cv,
        AVG(data_mb)                                 AS data_avg,
        SUM(dropped_calls) FILTER (WHERE month >= 4) AS dropped_last3,
        SUM(care_calls)    FILTER (WHERE month >= 4) AS care_last3,
        COUNT(*)           FILTER (WHERE voice_minutes < 10) AS months_almost_silent
    FROM usage_monthly
    GROUP BY customer_id
)
SELECT
    customer_id,
    minutes_last  / NULLIF(minutes_base, 0)     AS syn_minutes_last_vs_base,
    minutes_last2 / NULLIF(minutes_base, 0)     AS syn_minutes_last2_vs_base,
    minutes_slope / NULLIF(minutes_base, 0)     AS syn_minutes_slope_rel,
    minutes_cv                                  AS syn_minutes_cv,
    data_avg / 1024                             AS syn_data_gb_avg,
    data_last / NULLIF(data_base, 0)            AS syn_data_last_vs_base,
    calls_out_last / NULLIF(calls_out_base, 0)  AS syn_calls_out_last_vs_base,
    dropped_last3                               AS syn_dropped_last3,
    care_last3                                  AS syn_care_last3,
    months_almost_silent                        AS syn_months_almost_silent
FROM m
