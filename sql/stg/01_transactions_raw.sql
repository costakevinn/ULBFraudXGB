CREATE SCHEMA IF NOT EXISTS stg;

-- Raw copy of the CSV. source_row is the position of the row in the file.
CREATE OR REPLACE TABLE stg.transactions_raw AS
SELECT row_number() OVER () AS source_row, *
FROM read_csv('data/raw/creditcard.csv');