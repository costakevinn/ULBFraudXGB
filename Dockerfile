FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_HTTP_TIMEOUT=120 \
    UV_CONCURRENT_DOWNLOADS=1 \
    HOME=/tmp

RUN pip install --default-timeout=120 --retries 10 uv

WORKDIR /app

COPY pyproject.toml .
RUN uv pip install --system -r pyproject.toml

# DuckDB CLI, to run the .sql files directly
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://install.duckdb.org | HOME=/opt sh \
    && ln -s /opt/.duckdb/cli/latest/duckdb /usr/local/bin/duckdb \
    && duckdb --version

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--IdentityProvider.token="]