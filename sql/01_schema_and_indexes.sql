-- =============================================================================
-- 01_schema_and_indexes.sql
-- Production-grade PostgreSQL 15+ schema, constraints, indexes, and bulk load
-- Dataset: ULB / Kaggle Credit Card Fraud Detection (284,807 transactions, 48h)
-- =============================================================================

CREATE SCHEMA IF NOT EXISTS fraud_analytics;
SET search_path TO fraud_analytics, public;

DROP TABLE IF EXISTS model_predictions CASCADE;
DROP TABLE IF EXISTS transactions CASCADE;

CREATE TABLE transactions (
    tx_id           BIGSERIAL PRIMARY KEY,
    time_sec        NUMERIC(10, 2) NOT NULL CHECK (time_sec >= 0),
    v1  DOUBLE PRECISION NOT NULL, v2  DOUBLE PRECISION NOT NULL,
    v3  DOUBLE PRECISION NOT NULL, v4  DOUBLE PRECISION NOT NULL,
    v5  DOUBLE PRECISION NOT NULL, v6  DOUBLE PRECISION NOT NULL,
    v7  DOUBLE PRECISION NOT NULL, v8  DOUBLE PRECISION NOT NULL,
    v9  DOUBLE PRECISION NOT NULL, v10 DOUBLE PRECISION NOT NULL,
    v11 DOUBLE PRECISION NOT NULL, v12 DOUBLE PRECISION NOT NULL,
    v13 DOUBLE PRECISION NOT NULL, v14 DOUBLE PRECISION NOT NULL,
    v15 DOUBLE PRECISION NOT NULL, v16 DOUBLE PRECISION NOT NULL,
    v17 DOUBLE PRECISION NOT NULL, v18 DOUBLE PRECISION NOT NULL,
    v19 DOUBLE PRECISION NOT NULL, v20 DOUBLE PRECISION NOT NULL,
    v21 DOUBLE PRECISION NOT NULL, v22 DOUBLE PRECISION NOT NULL,
    v23 DOUBLE PRECISION NOT NULL, v24 DOUBLE PRECISION NOT NULL,
    v25 DOUBLE PRECISION NOT NULL, v26 DOUBLE PRECISION NOT NULL,
    v27 DOUBLE PRECISION NOT NULL, v28 DOUBLE PRECISION NOT NULL,
    amount          NUMERIC(12, 2) NOT NULL CHECK (amount >= 0),
    is_fraud        SMALLINT NOT NULL CHECK (is_fraud IN (0, 1)),
    -- Derived generated columns for fast slicing without redundant ETL writes
    hour_of_day     SMALLINT GENERATED ALWAYS AS ((FLOOR(time_sec / 3600.0)::INT) % 24) STORED,
    day_index       SMALLINT GENERATED ALWAYS AS (FLOOR(time_sec / 86400.0)::SMALLINT + 1) STORED,
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes tuned for analytical & real-time scoring queries
CREATE INDEX idx_tx_time_sec          ON transactions (time_sec);
CREATE INDEX idx_tx_hour_fraud        ON transactions (hour_of_day, is_fraud);
CREATE INDEX idx_tx_amount_desc       ON transactions (amount DESC);
-- Partial index keeps fraud lookups tiny (only 492 rows = 0.173% of table)
CREATE INDEX idx_tx_fraud_only        ON transactions (time_sec, amount) WHERE is_fraud = 1;
-- Partial index for card-testing zero-amount probes
CREATE INDEX idx_tx_zero_amount       ON transactions (time_sec) WHERE amount = 0;

-- Staging table for raw CSV bulk load (excludes tx_id & generated columns)
CREATE TABLE IF NOT EXISTS model_predictions (
    pred_id         BIGSERIAL PRIMARY KEY,
    tx_id           BIGINT NOT NULL REFERENCES transactions(tx_id) ON DELETE CASCADE,
    model_version   VARCHAR(64) NOT NULL,
    fraud_prob      DOUBLE PRECISION NOT NULL CHECK (fraud_prob >= 0.0 AND fraud_prob <= 1.0),
    threshold_used  DOUBLE PRECISION NOT NULL CHECK (threshold_used > 0.0 AND threshold_used < 1.0),
    predicted_fraud SMALLINT NOT NULL CHECK (predicted_fraud IN (0, 1)),
    risk_tier       VARCHAR(16) NOT NULL CHECK (risk_tier IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
    scored_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_pred_model_time ON model_predictions (model_version, scored_at DESC);
CREATE INDEX idx_pred_high_risk  ON model_predictions (fraud_prob DESC) WHERE risk_tier IN ('HIGH', 'CRITICAL');

-- Example bulk load using psql:
-- \copy fraud_analytics.transactions (time_sec, v1, ..., v28, amount, is_fraud)
-- FROM 'creditcard.csv' WITH (FORMAT csv, HEADER true);
