#!/usr/bin/env bash
# =============================================================================
#  deploy_aws_apprunner.sh — Simplified deployment via AWS App Runner
# =============================================================================
#
#  AWS App Runner is the EASIEST way to deploy:
#    - No VPC/subnet/security group management
#    - Automatic HTTPS endpoint
#    - Auto-scaling built in
#    - Pay per request (scales to zero)
#
#  Prerequisites:
#    1. AWS CLI v2 installed & configured
#    2. Docker installed
#
#  Usage:
#    chmod +x deploy/deploy_aws_apprunner.sh
#    ./deploy/deploy_aws_apprunner.sh
#
# =============================================================================

set -euo pipefail

AWS_REGION="${AWS_REGION:-ap-south-1}"
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_REPO_NAME="candlestick-api"
IMAGE_TAG="latest"
SERVICE_NAME="candlestick-api"
ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO_NAME}"

echo "══════════════════════════════════════════════════════════════"
echo "  Deploying to AWS App Runner (simplest option)"
echo "══════════════════════════════════════════════════════════════"

# ── Step 1: Create ECR repo ──────────────────────────────────────────────────
echo -e "\n[1/4] Ensuring ECR repository exists…"
aws ecr describe-repositories --repository-names "${ECR_REPO_NAME}" --region "${AWS_REGION}" 2>/dev/null \
  || aws ecr create-repository --repository-name "${ECR_REPO_NAME}" --region "${AWS_REGION}"

# ── Step 2: Build & push ─────────────────────────────────────────────────────
echo -e "\n[2/4] Building & pushing Docker image…"
docker build -t "${ECR_REPO_NAME}:${IMAGE_TAG}" .
aws ecr get-login-password --region "${AWS_REGION}" \
  | docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
docker tag "${ECR_REPO_NAME}:${IMAGE_TAG}" "${ECR_URI}:${IMAGE_TAG}"
docker push "${ECR_URI}:${IMAGE_TAG}"

# ── Step 3: Create App Runner access role ─────────────────────────────────────
echo -e "\n[3/4] Setting up IAM role for App Runner…"
ROLE_NAME="AppRunnerECRAccessRole"
aws iam get-role --role-name "${ROLE_NAME}" 2>/dev/null || {
  aws iam create-role \
    --role-name "${ROLE_NAME}" \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "build.apprunner.amazonaws.com"},
        "Action": "sts:AssumeRole"
      }]
    }'
  aws iam attach-role-policy \
    --role-name "${ROLE_NAME}" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess
  echo "Waiting for role propagation…"
  sleep 10
}

ACCESS_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/${ROLE_NAME}"

# ── Step 4: Create App Runner service ────────────────────────────────────────
echo -e "\n[4/4] Creating App Runner service…"

aws apprunner create-service \
  --service-name "${SERVICE_NAME}" \
  --source-configuration "{
    \"AuthenticationConfiguration\": {
      \"AccessRoleArn\": \"${ACCESS_ROLE_ARN}\"
    },
    \"ImageRepository\": {
      \"ImageIdentifier\": \"${ECR_URI}:${IMAGE_TAG}\",
      \"ImageRepositoryType\": \"ECR\",
      \"ImageConfiguration\": {
        \"Port\": \"8000\"
      }
    }
  }" \
  --instance-configuration "{
    \"Cpu\": \"1 vCPU\",
    \"Memory\": \"2 GB\"
  }" \
  --health-check-configuration "{
    \"Protocol\": \"HTTP\",
    \"Path\": \"/health\",
    \"Interval\": 10,
    \"Timeout\": 5,
    \"HealthyThreshold\": 1,
    \"UnhealthyThreshold\": 5
  }" \
  --region "${AWS_REGION}"

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  App Runner service is being created!"
echo ""
echo "  Check status:"
echo "    aws apprunner list-services --region ${AWS_REGION}"
echo ""
echo "  Once active, your API will have an HTTPS URL like:"
echo "    https://xxxxxxxx.${AWS_REGION}.awsapprunner.com"
echo ""
echo "  Swagger docs:  https://<your-url>/docs"
echo "══════════════════════════════════════════════════════════════"
