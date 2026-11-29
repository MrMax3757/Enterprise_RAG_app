#!/bin/bash
# =============================================================================
# One-Time AWS Infrastructure Setup for Enterprise RAG App
#
# Creates: ECR repo, ECS cluster, CloudWatch log group, SSM parameters,
#          IAM roles, Security Group, ALB, Target Group, ECS service.
#
# Prerequisites:
#   - AWS CLI v2 configured with admin permissions
#   - A VPC with public subnets (default VPC works fine)
#
# Usage:
#   chmod +x aws/setup-infra.sh
#   ./aws/setup-infra.sh
#
# After running this, fill in secrets with:
#   aws ssm put-parameter --name "/enterprise-rag/GROQ_API_KEY" \
#       --value "gsk_..." --type SecureString --overwrite
# =============================================================================
set -euo pipefail

AWS_REGION="${AWS_REGION:-us-east-1}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
APP_NAME="enterprise-rag-app"

echo "============================================"
echo "  Setting up AWS infrastructure"
echo "  Region  : ${AWS_REGION}"
echo "  Account : ${AWS_ACCOUNT_ID}"
echo "============================================"

# ---------- 1. ECR Repository ----------
echo "📦 Creating ECR repository..."
aws ecr create-repository \
  --repository-name "${APP_NAME}" \
  --region "${AWS_REGION}" \
  --image-scanning-configuration scanOnPush=true \
  2>/dev/null || echo "   (already exists)"

# ---------- 2. CloudWatch Log Group ----------
echo "📋 Creating CloudWatch log group..."
aws logs create-log-group \
  --log-group-name "/ecs/${APP_NAME}" \
  --region "${AWS_REGION}" \
  2>/dev/null || echo "   (already exists)"

# ---------- 3. SSM Parameters (placeholders) ----------
echo "🔑 Creating SSM parameter placeholders..."
for PARAM in GROQ_API_KEY QDRANT_API_KEY QDRANT_CLUSTER_ENDPOINT LOGFIRE_TOKEN; do
  aws ssm put-parameter \
    --name "/enterprise-rag/${PARAM}" \
    --value "CHANGE_ME" \
    --type SecureString \
    --region "${AWS_REGION}" \
    --no-overwrite \
    2>/dev/null || echo "   /enterprise-rag/${PARAM} already exists"
done

# ---------- 4. ECS Task Execution Role ----------
echo "👤 Creating ECS task execution role..."
cat > /tmp/ecs-trust-policy.json <<'EOF'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Service": "ecs-tasks.amazonaws.com" },
      "Action": "sts:AssumeRole"
    }
  ]
}
EOF

aws iam create-role \
  --role-name ecsTaskExecutionRole \
  --assume-role-policy-document file:///tmp/ecs-trust-policy.json \
  2>/dev/null || echo "   (role already exists)"

aws iam attach-role-policy \
  --role-name ecsTaskExecutionRole \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy \
  2>/dev/null || true

# Allow reading SSM parameters for secrets injection
cat > /tmp/ecs-ssm-policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ssm:GetParameters",
        "ssm:GetParameter"
      ],
      "Resource": "arn:aws:ssm:${AWS_REGION}:${AWS_ACCOUNT_ID}:parameter/enterprise-rag/*"
    }
  ]
}
EOF

aws iam put-role-policy \
  --role-name ecsTaskExecutionRole \
  --policy-name ECSSSMReadAccess \
  --policy-document file:///tmp/ecs-ssm-policy.json

# ---------- 5. ECS Cluster ----------
echo "🏗️  Creating ECS cluster..."
aws ecs create-cluster \
  --cluster-name enterprise-rag-cluster \
  --region "${AWS_REGION}" \
  2>/dev/null || echo "   (already exists)"

# ---------- 6. Register Task Definition ----------
echo "📝 Registering task definition..."
TASK_DEF=$(cat aws/task-definition.json \
  | sed "s/<ACCOUNT_ID>/${AWS_ACCOUNT_ID}/g" \
  | sed "s/<REGION>/${AWS_REGION}/g")

echo "${TASK_DEF}" | aws ecs register-task-definition \
  --cli-input-json file:///dev/stdin \
  --region "${AWS_REGION}" \
  > /dev/null

echo ""
echo "============================================"
echo "  ✅ Infrastructure ready!"
echo ""
echo "  Next steps:"
echo "  1. Set your secrets:"
echo "     aws ssm put-parameter --name '/enterprise-rag/GROQ_API_KEY' --value 'gsk_...' --type SecureString --overwrite"
echo "     aws ssm put-parameter --name '/enterprise-rag/QDRANT_API_KEY' --value '...' --type SecureString --overwrite"
echo "     aws ssm put-parameter --name '/enterprise-rag/QDRANT_CLUSTER_ENDPOINT' --value 'https://...' --type SecureString --overwrite"
echo ""
echo "  2. Build & push your image:"
echo "     ./aws/deploy.sh"
echo ""
echo "  3. Create the ECS service (see README for full command with VPC/subnets)."
echo "============================================"
