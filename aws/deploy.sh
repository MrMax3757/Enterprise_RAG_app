#!/bin/bash
# =============================================================================
# AWS ECS Fargate Deployment Script
# Builds, pushes to ECR, and updates the ECS service.
#
# Prerequisites:
#   - AWS CLI v2 configured (`aws configure`)
#   - Docker running locally
#   - ECR repository created (see README)
#   - ECS cluster + service already provisioned (first-time setup in README)
#
# Usage:
#   chmod +x aws/deploy.sh
#   ./aws/deploy.sh
#
# Override defaults with environment variables:
#   AWS_REGION=us-east-1 AWS_ACCOUNT_ID=123456789012 ./aws/deploy.sh
# =============================================================================
set -euo pipefail

# ---------- Configuration (override via env vars) ----------
AWS_REGION="${AWS_REGION:-us-east-1}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
ECR_REPO="enterprise-rag-app"
ECS_CLUSTER="enterprise-rag-cluster"
ECS_SERVICE="enterprise-rag-service"
IMAGE_TAG="${IMAGE_TAG:-latest}"

ECR_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}"

echo "============================================"
echo "  AWS ECS Fargate Deploy"
echo "  Region  : ${AWS_REGION}"
echo "  Account : ${AWS_ACCOUNT_ID}"
echo "  ECR     : ${ECR_URI}:${IMAGE_TAG}"
echo "  Cluster : ${ECS_CLUSTER}"
echo "  Service : ${ECS_SERVICE}"
echo "============================================"

# ---------- 1. Authenticate Docker with ECR ----------
echo "🔐 Logging in to ECR..."
aws ecr get-login-password --region "${AWS_REGION}" \
  | docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

# ---------- 2. Build Docker image ----------
echo "🏗️  Building Docker image..."
docker build -t "${ECR_REPO}:${IMAGE_TAG}" .

# ---------- 3. Tag and push to ECR ----------
echo "📦 Pushing image to ECR..."
docker tag "${ECR_REPO}:${IMAGE_TAG}" "${ECR_URI}:${IMAGE_TAG}"
docker push "${ECR_URI}:${IMAGE_TAG}"

# Also push with git SHA for traceability
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
docker tag "${ECR_REPO}:${IMAGE_TAG}" "${ECR_URI}:${GIT_SHA}"
docker push "${ECR_URI}:${GIT_SHA}"
echo "   Tagged: ${ECR_URI}:${GIT_SHA}"

# ---------- 4. Update ECS service (force new deployment) ----------
echo "🚀 Updating ECS service..."
aws ecs update-service \
  --cluster "${ECS_CLUSTER}" \
  --service "${ECS_SERVICE}" \
  --force-new-deployment \
  --region "${AWS_REGION}" \
  > /dev/null

echo ""
echo "✅ Deployment triggered!"
echo "   Monitor: https://${AWS_REGION}.console.aws.amazon.com/ecs/v2/clusters/${ECS_CLUSTER}/services/${ECS_SERVICE}"
echo ""
echo "   Wait for stable deployment:"
echo "   aws ecs wait services-stable --cluster ${ECS_CLUSTER} --services ${ECS_SERVICE} --region ${AWS_REGION}"
