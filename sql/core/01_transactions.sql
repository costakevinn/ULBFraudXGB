CREATE SCHEMA IF NOT EXISTS core;

CREATE OR REPLACE TABLE core.transactions (
    transaction_id BIGINT PRIMARY KEY,
    source_row     BIGINT,
    time_s         DOUBLE CHECK (time_s >= 0),
    v1 DOUBLE, v2 DOUBLE, v3 DOUBLE, v4 DOUBLE, v5 DOUBLE, v6 DOUBLE, v7 DOUBLE,
    v8 DOUBLE, v9 DOUBLE, v10 DOUBLE, v11 DOUBLE, v12 DOUBLE, v13 DOUBLE, v14 DOUBLE,
    v15 DOUBLE, v16 DOUBLE, v17 DOUBLE, v18 DOUBLE, v19 DOUBLE, v20 DOUBLE, v21 DOUBLE,
    v22 DOUBLE, v23 DOUBLE, v24 DOUBLE, v25 DOUBLE, v26 DOUBLE, v27 DOUBLE, v28 DOUBLE,
    amount         DOUBLE CHECK (amount >= 0),
    is_fraud       INTEGER NOT NULL CHECK (is_fraud IN (0, 1))
);

INSERT INTO core.transactions
WITH dedup AS (
    -- exact duplicates collapse into one row; keep the first position in the file
    SELECT * EXCLUDE (source_row), min(source_row) AS source_row
    FROM stg.transactions_raw
    GROUP BY ALL
)
SELECT
    row_number() OVER (ORDER BY "Time", source_row) AS transaction_id,
    source_row,
    dedup.* EXCLUDE (source_row)
FROM dedup;