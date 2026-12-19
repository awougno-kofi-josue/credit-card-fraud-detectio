-- 03_fraud_kpis_and_temporal.sql
-- Executive KPIs, hourly fraud rate spikes, and amount-band exposure

-- 1. Fraud vs Legitimate Financial Summary
SELECT
    CASE WHEN class = 1 THEN 'Fraudulent' ELSE 'Legitimate' END AS tx_type,
    COUNT(*) AS tx_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS volume_share_pct,
    ROUND(SUM(amount), 2) AS total_usd,
    ROUND(AVG(amount), 2) AS avg_usd,
    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY amount)::NUMERIC, 2) AS median_usd,
    ROUND(MAX(amount), 2) AS max_usd
FROM fraud.transactions_clean
GROUP BY class
ORDER BY class DESC;

-- 2. Hourly Fraud Rate (per 1,000 transactions)
SELECT
    hour_of_day,
    COUNT(*) AS total_tx,
    SUM(class) AS fraud_tx,
    ROUND(1000.0 * AVG(class), 2) AS fraud_per_1k_tx,
    ROUND(SUM(CASE WHEN class = 1 THEN amount ELSE 0 END), 2) AS fraud_usd
FROM fraud.transactions_clean
GROUP BY hour_of_day
ORDER BY fraud_per_1k_tx DESC;

-- 3. Exposure by Transaction Amount Band
SELECT
    amount_band,
    COUNT(*) AS total_tx,
    SUM(class) AS fraud_tx,
    ROUND(1000.0 * AVG(class), 2) AS fraud_per_1k_tx,
    ROUND(SUM(CASE WHEN class = 1 THEN amount ELSE 0 END), 2) AS fraud_usd
FROM fraud.transactions_clean
GROUP BY amount_band
ORDER BY fraud_usd DESC;
