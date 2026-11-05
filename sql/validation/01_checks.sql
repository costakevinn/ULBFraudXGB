CREATE SCHEMA IF NOT EXISTS validation;

-- core must match stg after removing exact duplicates
CREATE OR REPLACE TABLE validation.checks AS
WITH dedup AS (
    SELECT DISTINCT * EXCLUDE (source_row) FROM stg.transactions_raw
),
c AS (
    SELECT 'row count' AS check_name,
           (SELECT count(*) FROM dedup)::DOUBLE AS expected,
           (SELECT count(*) FROM core.transactions)::DOUBLE AS actual
    UNION ALL
    SELECT 'fraud count',
           (SELECT sum("Class") FROM dedup)::DOUBLE,
           (SELECT sum(is_fraud) FROM core.transactions)::DOUBLE
    UNION ALL
    SELECT 'sum of amount',
           (SELECT sum("Amount") FROM dedup),
           (SELECT sum(amount) FROM core.transactions)
)
SELECT *, abs(expected - actual) < 0.01 AS passed FROM c;