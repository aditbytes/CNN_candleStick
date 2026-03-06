# =============================================================================
#  Multi-stage Dockerfile for Candlestick CNN API
# =============================================================================
#  Build:  docker build -t candlestick-api .
#  Run:    docker run -p 8000:8000 candlestick-api
# =============================================================================

FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files & enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System dependencies for TA-Lib, matplotlib, and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    wget \
    libfreetype6-dev \
    libpng-dev \
    libjpeg62-turbo-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install TA-Lib C library from source
RUN wget -q http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz \
    && tar -xzf ta-lib-0.4.0-src.tar.gz \
    && cd ta-lib/ \
    && ./configure --prefix=/usr \
    && make -j$(nproc) \
    && make install \
    && cd .. \
    && rm -rf ta-lib ta-lib-0.4.0-src.tar.gz

WORKDIR /app

# Install Python deps (cached layer)
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt

# Copy source code and model
COPY config.py api.py ./
COPY src/ ./src/
COPY models/ ./models/

# Expose the API port
EXPOSE 8000

# Health check (Docker & ECS/ALB use this)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run with Uvicorn (production-grade ASGI server)
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
