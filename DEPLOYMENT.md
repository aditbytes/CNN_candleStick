# Deployment & API Guide

## Architecture Overview

```
┌─────────────────┐     HTTPS      ┌──────────────────────────────┐
│  Your Other App  │ ─────────────> │   AWS App Runner / ECS       │
│  (any language)  │ <───────JSON── │   ┌──────────────────────┐   │
└─────────────────┘                 │   │  FastAPI (api.py)     │   │
                                    │   │   └─ TF Model (.keras)│   │
                                    │   └──────────────────────┘   │
                                    └──────────────────────────────┘
```

## Files Created

| File | Purpose |
|------|---------|
| `api.py` | FastAPI REST API with `/predict/image` and `/predict/ohlc` endpoints |
| `Dockerfile` | Container image for the API server |
| `requirements-api.txt` | Additional Python packages for the API |
| `.dockerignore` | Keeps the Docker image small |
| `deploy/deploy_aws.sh` | Deploy to **AWS ECS Fargate** (more control) |
| `deploy/deploy_aws_apprunner.sh` | Deploy to **AWS App Runner** (easiest) |
| `client/candlestick_client.py` | Python SDK to call the API from any project |
| `client/example_usage.py` | Example showing how to integrate in another project |

---

## Step 1: Test Locally

```bash
# Install API dependencies
pip install -r requirements-api.txt

# Start the API server
python api.py
# → Server runs at http://localhost:8000
# → Swagger UI at http://localhost:8000/docs
```

Test with curl:
```bash
# Health check
curl http://localhost:8000/health

# Predict from an image
curl -X POST http://localhost:8000/predict/image \
  -F "file=@data/images/test/hammer/some_image.png"

# Predict from OHLC JSON
curl -X POST http://localhost:8000/predict/ohlc \
  -H "Content-Type: application/json" \
  -d '{
    "candles": [
      {"Date": "2023-06-01", "Open": 100, "High": 105, "Low": 98, "Close": 103},
      ... (20 candles total)
    ]
  }'
```

## Step 2: Test with Docker

```bash
# Build
docker build -t candlestick-api .

# Run
docker run -p 8000:8000 candlestick-api

# Test
curl http://localhost:8000/health
```

## Step 3: Deploy to AWS

### Option A: AWS App Runner (Recommended — Simplest)

App Runner gives you an HTTPS URL with auto-scaling, no VPC/networking to manage.

**Prerequisites:**
1. [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) installed
2. AWS account configured: `aws configure`
3. Docker installed

```bash
chmod +x deploy/deploy_aws_apprunner.sh
./deploy/deploy_aws_apprunner.sh
```

This will:
1. Create an ECR repository
2. Build & push your Docker image
3. Create an IAM role for App Runner
4. Deploy the service

After ~5 minutes, you'll get a URL like:
```
https://xxxxxxxx.ap-south-1.awsapprunner.com
```

### Option B: AWS ECS Fargate (More Control)

Better for production — you can add load balancers, custom domains, VPC peering, etc.

```bash
chmod +x deploy/deploy_aws.sh
./deploy/deploy_aws.sh
```

---

## Step 4: Use the API in Another Project

### Quick Start (just copy `candlestick_client.py` to your project)

```bash
pip install requests
cp client/candlestick_client.py /path/to/your/project/
```

### Usage in Python

```python
from candlestick_client import CandlestickAPI

api = CandlestickAPI("https://your-url.awsapprunner.com")

# From OHLC data (most common use case)
candles = [
    {"Date": "2023-06-01", "Open": 100, "High": 105, "Low": 98,  "Close": 103},
    {"Date": "2023-06-02", "Open": 103, "High": 108, "Low": 101, "Close": 107},
    # … 20 candles total
]
result = api.predict_ohlc(candles)
print(result.pattern)      # "hammer"
print(result.confidence)   # 0.9234
print(result.is_pattern)   # True

# From an image file
result = api.predict_image("chart.png")

# From a pandas DataFrame
result = api.predict_dataframe(df)
```

### Usage in JavaScript / Node.js

```javascript
const response = await fetch("https://your-url.awsapprunner.com/predict/ohlc", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    candles: [
      { Date: "2023-06-01", Open: 100, High: 105, Low: 98, Close: 103 },
      // … 20 candles
    ]
  })
});

const result = await response.json();
console.log(result.pattern, result.confidence);
```

### Usage with cURL (any language)

```bash
curl -X POST https://your-url.awsapprunner.com/predict/ohlc \
  -H "Content-Type: application/json" \
  -d '{"candles": [...]}'
```

---

## API Reference

### `GET /health`
Returns `{"status": "healthy", "model_loaded": true, ...}`

### `GET /classes`
Returns `{"classes": ["dark_cloud_cover", "doji", ...], "count": 16}`

### `POST /predict/image`
Upload a chart image (PNG/JPEG). Returns pattern prediction.

**Request:** multipart form with `file` field

**Response:**
```json
{
  "pattern": "hammer",
  "confidence": 0.9234,
  "all_probabilities": {"hammer": 0.9234, "doji": 0.0312, ...},
  "inference_time_ms": 45.2
}
```

### `POST /predict/ohlc`
Send OHLC candle data as JSON. The API renders a chart in-memory and classifies it.

**Request:**
```json
{
  "candles": [
    {"Date": "2023-06-01", "Open": 100, "High": 105, "Low": 98, "Close": 103},
    ...
  ]
}
```

**Response:** Same as `/predict/image`

---

## Estimated AWS Costs

| Service | Config | ~Monthly Cost |
|---------|--------|---------------|
| **App Runner** | 1 vCPU, 2GB, pay-per-request | $5–25 (scales to zero) |
| **ECS Fargate** | 1 vCPU, 2GB, always-on | ~$35 |
| **ECR** | Image storage | < $1 |

---

## Updating the Model

After retraining:

```bash
# Rebuild and push
docker build -t candlestick-api .

# For App Runner — it auto-deploys from ECR
# For ECS — force a new deployment
aws ecs update-service --cluster candlestick-cluster \
  --service candlestick-service --force-new-deployment
```
