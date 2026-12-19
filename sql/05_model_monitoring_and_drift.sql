-- =============================================================================
-- 05_model_monitoring_and_drift.sql
-- Production monitoring: Population Stability Index (PSI), alert queue KPIs,
-- and expected dollar savings vs. no-model baseline
-- =============================================================================

SET search_path TO fraud_analytics, public;

-- 1. Operational KPI view per model version (cost matrix: FP=$5, FN=amount)
CREATE OR REPLACE VIEW v_model_operational_kpis AS
SELECT
    p.model_version,
    COUNT(*)                                                        AS scored_tx,
    COUNT(*) FILTER (WHERE p.predicted_fraud = 1)                   AS alerts_raised,
    ROUND(100.0 * AVG(p.predicted_fraud), 3)                        AS alert_rate_pct,
    COUNT(*) FILTER (WHERE p.predicted_fraud = 1 AND t.is_fraud = 1) AS tp,
    COUNT(*) FILTER (WHERE p.predicted_fraud = 1 AND t.is_fraud = 0) AS fp,
    COUNT(*) FILTER (WHERE p.predicted_fraud = 0 AND t.is_fraud = 1) AS fn,
    ROUND(
        SUM(t.amount) FILTER (WHERE p.predicted_fraud = 1 AND t.is_fraud = 1)::NUMERIC, 2
    )                                                               AS fraud_usd_blocked,
    ROUND(
        SUM(t.amount) FILTER (WHERE p.predicted_fraud = 0 AND t.is_fraud = 1)::NUMERIC, 2
    )                                                               AS fraud_usd_missed,
    ROUND(
        (5.0 * COUNT(*) FILTER (WHERE p.predicted_fraud = 1 AND t.is_fraud = 0))::NUMERIC, 2
    )                                                               AS review_cost_usd
FROM model_predictions p
JOIN transactions t ON t.tx_id = p.tx_id
GROUP BY p.model_version;

-- 2. Population Stability Index (PSI) between Day 1 (baseline) and Day 2 (current)
--    PSI < 0.10: stable | 0.10 - 0.25: moderate shift | > 0.25: retrain alert
WITH binned AS (
    SELECT
        day_index,
        WIDTH_BUCKET(v14, -10.0, 10.0, 10) AS v14_bin
    FROM transactions
),
dist AS (
    SELECT
        v14_bin,
        COUNT(*) FILTER (WHERE day_index = 1)::DOUBLE PRECISION AS n_base,
        COUNT(*) FILTER (WHERE day_index = 2)::DOUBLE PRECISION AS n_curr
    FROM binned
    GROUP BY v14_bin
),
props AS (
    SELECT
        v14_bin,
        GREATEST(n_base / NULLIF(SUM(n_base) OVER (), 0), 1e-6) AS p_base,
        GREATEST(n_curr / NULLIF(SUM(n_curr) OVER (), 0), 1e-6) AS p_curr
    FROM dist
)
SELECT
    ROUND(SUM((p_curr - p_base) * LN(p_curr / p_base))::NUMERIC, 5) AS v14_psi_day1_vs_day2,
    CASE
        WHEN SUM((p_curr - p_base) * LN(p_curr / p_base)) < 0.10 THEN 'STABLE'
        WHEN SUM((p_curr - p_base) * LN(p_curr / p_base)) < 0.25 THEN 'MODERATE_DRIFT'
        ELSE 'RETRAIN_REQUIRED'
    END AS drift_status
FROM props;
