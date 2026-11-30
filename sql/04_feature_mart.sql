-- Final feature mart: one row per subscriber, real + synthetic features.
-- LEFT JOIN because the 156 subscribers without usage data have no synthetic rows.

SELECT
    s.*,
    u.* EXCLUDE (customer_id),
    b.* EXCLUDE (customer_id)
FROM subscriber_features s
LEFT JOIN usage_features   u USING (customer_id)
LEFT JOIN billing_features b USING (customer_id)
ORDER BY s.customer_id
