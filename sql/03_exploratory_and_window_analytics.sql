-- =============================================================================
-- 03_exploratory_and_window_analytics.sql
-- Window functions, rolling 6-hour exposure, NTILE amount deciles, and
-- Pareto cumulative fraud dollar share
-- =============================================================================

SET search_path TO fraud_analytics, public;

-- 1. Hourly fraud profile with rolling 3-hour moving average fraud rate
WITH hourly AS (
    SELECT
        hour_of_day,
        COUNT(*)                                    AS tx_count,
        SUM(is_fraud)                               AS fraud_count,
        ROUND(SUM(amount)::NUMERIC, 2)              AS total_volume_usd,
        ROUND(SUM(amount) FILTER (WHERE is_fraud = 1)::NUMERIC, 2) AS fraud_volume_usd,
        ROUND(1000.0 * AVG(is_fraud), 2)            AS fraud_per_1000
    FROM transactions
    GROUP BY hour_of_day
)
SELECT
    hour_of_day,
    tx_count,
    fraud_count,
    fraud_per_1000,
    ROUND(AVG(fraud_per_1000) OVER (
        ORDER BY hour_of_day
        ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING
    )::NUMERIC, 2)                                  AS rolling_3h_fraud_per_1000,
    COALESCE(fraud_volume_usd, 0)                   AS fraud_volume_usd,
    RANK() OVER (ORDER BY fraud_per_1000 DESC)      AS risk_hour_rank
FROM hourly
ORDER BY hour_of_day;

-- 2. Amount decile risk analysis via NTILE(10)
WITH deciles AS (
    SELECT
        amount,
        is_fraud,
        NTILE(10) OVER (ORDER BY amount) AS amount_decile
    FROM transactions
)
SELECT
    amount_decile,
    MIN(amount)                             AS min_amt,
    MAX(amount)                             AS max_amt,
    COUNT(*)                                AS tx_count,
    SUM(is_fraud)                           AS fraud_count,
    ROUND(1000.0 * AVG(is_fraud), 2)        AS fraud_per_1000,
    ROUND(SUM(amount) FILTER (WHERE is_fraud = 1)::NUMERIC, 2) AS fraud_dollars
FROM deciles
GROUP BY amount_decile
ORDER BY amount_decile;

-- 3. Cumulative share of fraudulent dollar exposure (Pareto curve)
WITH ordered_fraud AS (
    SELECT
        tx_id,
        amount,
        ROW_NUMBER() OVER (ORDER BY amount DESC) AS fraud_rank,
        COUNT(*) OVER ()                          AS total_frauds,
        SUM(amount) OVER (ORDER BY amount DESC)   AS cum_fraud_dollars,
        SUM(amount) OVER ()                       AS all_fraud_dollars
    FROM transactions
    WHERE is_fraud = 1
)
SELECT
    fraud_rank,
    amount,
    ROUND(100.0 * fraud_rank / total_frauds, 2)                 AS pct_of_fraud_cases,
    ROUND(100.0 * cum_fraud_dollars / all_fraud_dollars, 2)     AS pct_of_fraud_dollars
FROM ordered_fraud
WHERE fraud_rank IN (10, 25, 50, 100, 150, 200, 300, 492)
ORDER BY fraud_rank;
