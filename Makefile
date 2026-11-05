export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)

EXEC = docker compose exec -T jupyter

.PHONY: up build data db train evaluate

up:
	docker compose up

build:
	docker compose up --build

data:
	mkdir -p data/raw
	$(EXEC) python etl/01_download.py

db:
	mkdir -p data/db
	$(EXEC) duckdb -bail data/db/ulb_fraud.duckdb < sql/build.sql

train:
	$(EXEC) python -m ulbfraudxgb.train

evaluate:
	$(EXEC) python -m ulbfraudxgb.evaluate