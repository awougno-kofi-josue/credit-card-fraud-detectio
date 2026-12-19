-- =============================================================================
-- 04_anomaly_scoring_and_rules.sql
-- Pure-SQL Z-score anomaly rule engine & precision/recall evaluation baseline
-- =============================================================================

SET search_path TO fraud_analytics, public;

WITH legit_stats AS (
    SELECT
        AVG(v14) AS mu_v14, STDDEV_POP(v14) AS sd_v14,
        AVG(v17) AS mu_v17, STDDEV_POP(v17) AS sd_v17,
        AVG(v12) AS mu_v12, STDDEV_POP(v12) AS sd_v12,
        AVG(v10) AS mu_v10, STDDEV_POP(v10) AS sd_v10,
        AVG(v4)  AS mu_v4,  STDDEV_POP(v4)  AS sd_v4
    FROM transactions
    WHERE is_fraud = 0
),
scored AS (
    SELECT
        t.tx_id,
        t.time_sec,
        t.hour_of_day,
        t.amount,
        t.is_fraud,
        -- Directional anomaly Z-scores aligned with fraud correlation sign
        ((t.v14 - s.mu_v14) / NULLIF(s.sd_v14, 0)) AS z_v14,
        ((t.v17 - s.mu_v17) / NULLIF(s.sd_v17, 0)) AS z_v17,
        ((t.v12 - s.mu_v12) / NULLIF(s.sd_v12, 0)) AS z_v12,
        ((t.v10 - s.mu_v10) / NULLIF(s.sd_v10, 0)) AS z_v10,
        ((t.v4  - s.mu_v4)  / NULLIF(s.sd_v4, 0))  AS z_v4
    FROM transactions t
    CROSS JOIN legit_stats s
),
tiered AS (
    SELECT
        *,
        CASE
            WHEN z_v14 <= -4.0 AND z_v17 <= -3.5 THEN 'CRITICAL'
            WHEN z_v14 <= -3.0 OR  z_v17 <= -3.0 OR z_v12 <= -3.5 THEN 'HIGH'
            WHEN (z_v10 <= -2.5 AND z_v4 >= 2.0) OR (hour_of_day BETWEEN 1 AND 5 AND amount >= 200) THEN 'MEDIUM'
            ELSE 'LOW'
        END AS rule_tier
    FROM scored
)
SELECT
    rule_tier,
    COUNT(*)                                        AS tx_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 3) AS pct_of_volume,
    SUM(is_fraud)                                   AS actual_frauds,
    ROUND(100.0 * AVG(is_fraud), 2)                 AS precision_pct,
    ROUND(100.0 * SUM(is_fraud) / NULLIF(SUM(SUM(is_fraud)) OVER (), 0), 2) AS recall_share_pct
FROM tiered
GROUP BY rule_tier
ORDER BY CASE rule_tier
    WHEN 'CRITICAL' THEN 1
    WHEN 'HIGH'     THEN 2
    WHEN 'MEDIUM'   THEN 3
    ELSE 4
END;
