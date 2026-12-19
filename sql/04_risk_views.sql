-- 04_risk_views.sql
-- BI-ready risk monitoring view for dashboards

CREATE OR REPLACE VIEW fraud.v_high_risk_alerts AS
SELECT
    tx_id,
    hour_of_day,
    amount,
    amount_band,
    v14,
    v17,
    v10,
    v12,
    class,
    CASE
        WHEN v14 < -5 AND v17 < -4 THEN 'Critical'
        WHEN v14 < -3 OR v17 < -2.5 THEN 'High'
        WHEN v12 < -3 OR v10 < -2.5 THEN 'Medium'
        ELSE 'Low'
    END AS rule_risk_tier
FROM fraud.transactions_clean;
