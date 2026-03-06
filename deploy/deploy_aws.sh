#!/usr/bin/env bash
# =============================================================================
#  deploy_aws.sh — One-command deployment to AWS ECS (Fargate)
# =============================================================================
#
#  Prerequisites:
#    1. AWS CLI v2 installed & configured (aws configure)
#    2. Docker installed
#    3. Model trained and saved at models/candlestick_cnn.keras
#
#  Usage:
#    chmod +x deploy/deploy_aws.sh
#    ./deploy/deploy_aws.sh
#
# =============================================================================

set -euo pipefail

# ── Configuration (edit these) ────────────────────────────────────────────────
AWS_REGION="${AWS_REGION:-ap-south-1}"
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_REPO_NAME="candlestick-api"
ECS_CLUSTER_NAME="candlestick-cluster"
ECS_SERVICE_NAME="candlestick-service"
ECS_TASK_FAMILY="candlestick-task"
CONTAINER_NAME="candlestick-api"
IMAGE_TAG="latest"
CPU="1024"         # 1 vCPU
MEMORY="2048"      # 2 GB RAM (TensorFlow needs this)
DESIRED_COUNT=1

ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO_NAME}"

echo "══════════════════════════════════════════════════════════════"
echo "  Deploying Candlestick API to AWS ECS Fargate"
echo "  Region:  ${AWS_REGION}"
echo "  Account: ${AWS_ACCOUNT_ID}"
echo "══════════════════════════════════════════════════════════════"

# ── Step 1: Create ECR repository (if not exists) ────────────────────────────
echo -e "\n[1/6] Creating ECR repository…"
aws ecr describe-repositories --repository-names "${ECR_REPO_NAME}" --region "${AWS_REGION}" 2>/dev/null \
  || aws ecr create-repository \
       --repository-name "${ECR_REPO_NAME}" \
       --region "${AWS_REGION}" \
       --image-scanning-configuration scanOnPush=true

# ── Step 2: Build Docker image ───────────────────────────────────────────────
echo -e "\n[2/6] Building Docker image…"
docker build -t "${ECR_REPO_NAME}:${IMAGE_TAG}" .

# ── Step 3: Push to ECR ──────────────────────────────────────────────────────
echo -e "\n[3/6] Pushing image to ECR…"
aws ecr get-login-password --region "${AWS_REGION}" \
  | docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
docker tag "${ECR_REPO_NAME}:${IMAGE_TAG}" "${ECR_URI}:${IMAGE_TAG}"
docker push "${ECR_URI}:${IMAGE_TAG}"

# ── Step 4: Create ECS cluster (if not exists) ───────────────────────────────
echo -e "\n[4/6] Ensuring ECS cluster exists…"
aws ecs describe-clusters --clusters "${ECS_CLUSTER_NAME}" --region "${AWS_REGION}" \
  --query 'clusters[0].status' --output text 2>/dev/null | grep -q ACTIVE \
  || aws ecs create-cluster --cluster-name "${ECS_CLUSTER_NAME}" --region "${AWS_REGION}"

# ── Step 5: Create/update task definition ─────────────────────────────────────
echo -e "\n[5/6] Registering task definition…"

# Create execution role if it doesn't exist
EXEC_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/ecsTaskExecutionRole"
aws iam get-role --role-name ecsTaskExecutionRole 2>/dev/null || {
  aws iam create-role \
    --role-name ecsTaskExecutionRole \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "ecs-tasks.amazonaws.com"},
        "Action": "sts:AssumeRole"
      }]
    }'
  aws iam attach-role-policy \
    --role-name ecsTaskExecutionRole \
    --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy
}

TASK_DEF=$(cat <<EOF
{
  "family": "${ECS_TASK_FAMILY}",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "${CPU}",
  "memory": "${MEMORY}",
  "executionRoleArn": "arn:aws:iam::${AWS_ACCOUNT_ID}:role/ecsTaskExecutionRole",
  "containerDefinitions": [{
    "name": "${CONTAINER_NAME}",
    "image": "${ECR_URI}:${IMAGE_TAG}",
    "portMappings": [{
      "containerPort": 8000,
      "protocol": "tcp"
    }],
    "essential": true,
    "logConfiguration": {
      "logDriver": "awslogs",
      "options": {
        "awslogs-group": "/ecs/${ECS_TASK_FAMILY}",
        "awslogs-region": "${AWS_REGION}",
        "awslogs-stream-prefix": "ecs",
        "awslogs-create-group": "true"
      }
    },
    "healthCheck": {
      "command": ["CMD-SHELL", "python -c \"import urllib.request; urllib.request.urlopen('http://localhost:8000/health')\" || exit 1"],
      "interval": 30,
      "timeout": 10,
      "retries": 3,
      "startPeriod": 60
    }
  }]
}
EOF
)

echo "${TASK_DEF}" > /tmp/candlestick-task-def.json
aws ecs register-task-definition \
  --cli-input-json file:///tmp/candlestick-task-def.json \
  --region "${AWS_REGION}"

# ── Step 6: Create/Update ECS service ────────────────────────────────────────
echo -e "\n[6/6] Creating/updating ECS service…"

# Get default VPC and subnets
VPC_ID=$(aws ec2 describe-vpcs --filters "Name=isDefault,Values=true" \
  --query "Vpcs[0].VpcId" --output text --region "${AWS_REGION}")

SUBNETS=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=${VPC_ID}" \
  --query "Subnets[*].SubnetId" --output text --region "${AWS_REGION}" | tr '\t' ',')

# Create security group allowing port 8000
SG_NAME="candlestick-api-sg"
SG_ID=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=${SG_NAME}" "Name=vpc-id,Values=${VPC_ID}" \
  --query "SecurityGroups[0].GroupId" --output text --region "${AWS_REGION}" 2>/dev/null)

if [ "${SG_ID}" = "None" ] || [ -z "${SG_ID}" ]; then
  SG_ID=$(aws ec2 create-security-group \
    --group-name "${SG_NAME}" \
    --description "Allow HTTP traffic to Candlestick API" \
    --vpc-id "${VPC_ID}" \
    --query "GroupId" --output text --region "${AWS_REGION}")

  aws ec2 authorize-security-group-ingress \
    --group-id "${SG_ID}" \
    --protocol tcp --port 8000 --cidr 0.0.0.0/0 \
    --region "${AWS_REGION}"
fi

# Check if service exists and update, otherwise create
SERVICE_STATUS=$(aws ecs describe-services --cluster "${ECS_CLUSTER_NAME}" --services "${ECS_SERVICE_NAME}" \
  --query "services[0].status" --output text --region "${AWS_REGION}" 2>/dev/null || echo "MISSING")

if [ "${SERVICE_STATUS}" = "ACTIVE" ]; then
  aws ecs update-service \
    --cluster "${ECS_CLUSTER_NAME}" \
    --service "${ECS_SERVICE_NAME}" \
    --task-definition "${ECS_TASK_FAMILY}" \
    --desired-count "${DESIRED_COUNT}" \
    --force-new-deployment \
    --region "${AWS_REGION}" > /dev/null
  echo "Service updated with new deployment."
else
  aws ecs create-service \
    --cluster "${ECS_CLUSTER_NAME}" \
    --service-name "${ECS_SERVICE_NAME}" \
    --task-definition "${ECS_TASK_FAMILY}" \
    --desired-count "${DESIRED_COUNT}" \
    --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={subnets=[${SUBNETS}],securityGroups=[${SG_ID}],assignPublicIp=ENABLED}" \
    --region "${AWS_REGION}" > /dev/null
  echo "Service created."
fi

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "  Deployment complete!"
echo ""
echo "  Wait ~2 minutes for the task to start, then find the public IP:"
echo "    TASK_ARN=\$(aws ecs list-tasks --cluster ${ECS_CLUSTER_NAME} --query 'taskArns[0]' --output text --region ${AWS_REGION})"
echo "    ENI_ID=\$(aws ecs describe-tasks --cluster ${ECS_CLUSTER_NAME} --tasks \$TASK_ARN --query 'tasks[0].attachments[0].details[?name==\`networkInterfaceId\`].value' --output text --region ${AWS_REGION})"
echo "    aws ec2 describe-network-interfaces --network-interface-ids \$ENI_ID --query 'NetworkInterfaces[0].Association.PublicIp' --output text --region ${AWS_REGION}"
echo ""
echo "  API will be at:  http://<PUBLIC_IP>:8000"
echo "  Swagger docs:    http://<PUBLIC_IP>:8000/docs"
echo "══════════════════════════════════════════════════════════════"
