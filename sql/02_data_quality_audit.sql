-- =============================================================================
-- 02_data_quality_audit.sql
-- Comprehensive data quality checks: nulls, exact duplicates, zero-amount probes,
-- amount quantiles, and temporal gaps
-- =============================================================================

SET search_path TO fraud_analytics, public;

-- 1. Core volume, class imbalance, and completeness check
SELECT
    COUNT(*)                                                AS total_rows,
    COUNT(*) FILTER (WHERE is_fraud = 0)                    AS legit_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)                    AS fraud_count,
    ROUND(100.0 * AVG(is_fraud), 4)                         AS fraud_rate_pct,
    COUNT(*) FILTER (WHERE amount IS NULL OR time_sec IS NULL) AS critical_nulls,
    MIN(time_sec)                                           AS min_time_sec,
    MAX(time_sec)                                           AS max_time_sec,
    ROUND(MAX(time_sec) / 3600.0, 2)                        AS span_hours
FROM transactions;

-- 2. Exact duplicate detection across all raw signal columns
WITH ranked_dups AS (
    SELECT
        tx_id,
        is_fraud,
        amount,
        ROW_NUMBER() OVER (
            PARTITION BY time_sec, amount, is_fraud,
                         v1, v2, v3, v4, v5, v6, v7, v8, v9, v10,
                         v11, v12, v13, v14, v15, v16, v17, v18, v19, v20,
                         v21, v22, v23, v24, v25, v26, v27, v28
            ORDER BY tx_id
        ) AS rn
    FROM transactions
)
SELECT
    COUNT(*)                                AS exact_duplicate_rows,
    COUNT(*) FILTER (WHERE is_fraud = 1)    AS duplicate_fraud_rows,
    ROUND(SUM(amount)::NUMERIC, 2)          AS duplicate_volume_usd
FROM ranked_dups
WHERE rn > 1;

-- 3. Zero-amount transactions (classic card-testing / pre-authorization probes)
SELECT
    CASE WHEN amount = 0 THEN 'zero_amount' ELSE 'positive_amount' END AS bucket,
    COUNT(*)                                AS tx_count,
    COUNT(*) FILTER (WHERE is_fraud = 1)    AS fraud_count,
    ROUND(1000.0 * AVG(is_fraud), 2)        AS fraud_per_1000_tx,
    ROUND(AVG(amount)::NUMERIC, 2)          AS avg_amount_usd
FROM transactions
GROUP BY 1
ORDER BY 1;

-- 4. Temporal gap audit (detect ingestion drops or overnight pauses)
WITH gaps AS (
    SELECT
        tx_id,
        time_sec,
        time_sec - LAG(time_sec) OVER (ORDER BY time_sec, tx_id) AS delta_sec
    FROM transactions
)
SELECT
    COUNT(*) FILTER (WHERE delta_sec > 30)  AS gaps_gt_30s,
    COUNT(*) FILTER (WHERE delta_sec > 60)  AS gaps_gt_60s,
    MAX(delta_sec)                          AS max_gap_sec,
    ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY delta_sec)::NUMERIC, 2) AS p99_gap_sec
FROM gaps
WHERE delta_sec IS NOT NULL;
