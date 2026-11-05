.read sql/stg/01_transactions_raw.sql
.read sql/core/01_transactions.sql
.read sql/validation/01_checks.sql

SELECT * FROM validation.checks;