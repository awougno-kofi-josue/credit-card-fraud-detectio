-- 02_data_quality_and_audit.sql
-- Audit completeness, duplicate patterns, and extreme value flags

-- 1. Check row count & class imbalance
SELECT
    COUNT(*) AS total_rows,
    SUM(class) AS fraud_rows,
    ROUND(100.0 * AVG(class), 4) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN class = 1 THEN amount ELSE 0 END), 2) AS total_fraud_usd
FROM fraud.transactions_raw;

-- 2. Check exact duplicates across feature columns
SELECT COUNT(*) AS duplicate_groups
FROM (
    SELECT time_s, amount, v1, v14, v17, class, COUNT(*) AS c
    FROM fraud.transactions_raw
    GROUP BY time_s, amount, v1, v14, v17, class
    HAVING COUNT(*) > 1
) d;

-- 3. Zero-amount authorization test transactions
SELECT
    class,
    COUNT(*) AS zero_amount_tx
FROM fraud.transactions_raw
WHERE amount = 0
GROUP BY class;

-- 4. Build clean analytical table with temporal & amount bands
DROP TABLE IF EXISTS fraud.transactions_clean;
CREATE TABLE fraud.transactions_clean AS
SELECT
    tx_id,
    time_s,
    MOD(FLOOR(time_s / 3600.0)::INT, 24) AS hour_of_day,
    amount,
    LN(1 + amount) AS log_amount,
    CASE
        WHEN amount = 0 THEN '$0 (Auth Check)'
        WHEN amount <= 25 THEN '$0.01 - $25'
        WHEN amount <= 100 THEN '$25 - $100'
        WHEN amount <= 500 THEN '$100 - $500'
        ELSE '$500+'
    END AS amount_band,
    v1, v2, v3, v4, v7, v10, v11, v12, v14, v16, v17, v18,
    class
FROM fraud.transactions_raw;

CREATE INDEX idx_fraud_class ON fraud.transactions_clean (class);
CREATE INDEX idx_fraud_hour  ON fraud.transactions_clean (hour_of_day);
