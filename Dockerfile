FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app

# Install system dependencies for ML libraries
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt \
    && python -m pip check

# Create non-root user
RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid 1000 --create-home app

# Prepare working directories before copying weights to avoid duplicating layers
RUN mkdir -p data artifacts demo manifests reports \
    && chown -R 1000:1000 /app

# Copy application sources
COPY --chown=1000:1000 . .

USER 1000:1000

# Streamlit Dashboard and HTTP API ports
EXPOSE 8501 8000

CMD ["python", "-m", "streamlit", "run", "app/dashboard.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]

