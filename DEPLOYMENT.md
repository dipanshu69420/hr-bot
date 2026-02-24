# HR Bot — AWS Deployment Guide

This guide covers building, pushing, and deploying the HR Bot using Docker, ECR (Elastic Container Registry), and ECS (Elastic Container Service) on AWS.

---

## Prerequisites

1. **AWS Account** with appropriate IAM permissions
2. **GitHub Repository** with this code
3. **Local Tools** (for manual deployment):
   - `aws-cli` v2: [install](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
   - `docker`: [install](https://docs.docker.com/get-docker/)
4. **AWS Credentials** configured locally:
   ```bash
   aws configure
   # Enter your Access Key ID, Secret Access Key, region (us-east-1), output format (json)
   ```

---

## Step 1: Create AWS ECR Repository

### Using AWS CLI (Local)

```bash
aws ecr create-repository \
  --repository-name hr-recruitment-bot \
  --region us-east-1 \
  --image-tag-mutability MUTABLE \
  --image-scan-on-push true
```

### Using AWS Console

1. Go to **Elastic Container Registry (ECR)** → **Repositories**
2. Click **Create Repository**
3. Name: `hr-recruitment-bot`
4. Leave other defaults and click **Create Repository**
5. Copy the **Repository URI** (you'll need it for pushing images)

---

## Step 2: Set Up GitHub Secrets (for CI/CD)

In your GitHub repository:

1. Go to **Settings** → **Secrets and variables** → **Actions**
2. Click **New repository secret** and add:

| Secret Name | Value |
|---|---|
| `AWS_ACCESS_KEY_ID` | Your AWS Access Key ID |
| `AWS_SECRET_ACCESS_KEY` | Your AWS Secret Access Key |

**⚠️ Never commit these secrets to the repository.**

---

## Step 3: (Optional) Manual Docker Build & Push

If you want to test locally before pushing to ECR:

### Build the Docker Image

```bash
docker build -f Dockerfile -t hr-recruitment-bot:latest .
```

### Test the Container Locally

```bash
docker run -it -p 8080:8080 \
  -e GOOGLE_API_KEY="your-key-here" \
  -e HR_EMAIL="hr@company.com" \
  hr-recruitment-bot:latest
```

Visit `http://localhost:8080/health` to verify it's running.

### Push to ECR

```bash
# Get your AWS account ID
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_REGISTRY="$AWS_ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com"
ECR_REPOSITORY="hr-recruitment-bot"

# Login to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin $ECR_REGISTRY

# Tag the image
docker tag hr-recruitment-bot:latest "$ECR_REGISTRY/$ECR_REPOSITORY:latest"
docker tag hr-recruitment-bot:latest "$ECR_REGISTRY/$ECR_REPOSITORY:$(git rev-parse --short HEAD)"

# Push to ECR
docker push "$ECR_REGISTRY/$ECR_REPOSITORY:latest"
docker push "$ECR_REGISTRY/$ECR_REPOSITORY:$(git rev-parse --short HEAD)"
```

---

## Step 4: GitHub Actions CI/CD (Automated)

Push to `main` branch to trigger the automated pipeline:

```bash
git add .
git commit -m "Deploy to AWS"
git push origin main
```

### What Happens Automatically

1. **Test Job** (runs on all PRs and pushes):
   - Installs dependencies
   - Runs unit tests
   - Fails fast on test failure

2. **Build & Push Job** (runs on `main` branch only, after tests pass):
   - Builds Docker image
   - Pushes to ECR with Git commit SHA + `latest` tags
   - Outputs the image URI for deployment

3. **Deploy Job** (runs after build, on `main` only):
   - Updates the ECS service to use the new image
   - Waits for the deployment to stabilize (5–10 minutes)
   - Logs success/failure

### Monitor the Pipeline

1. Go to your GitHub repository → **Actions** tab
2. Click the workflow run to see logs
3. Expand each job to see detailed output

---

## Step 5: Set Up ECS Fargate Cluster (First Time)

If you don't already have an ECS cluster, create one using the AWS CDK or Console:

### Using AWS Console (Manual)

1. **Create an ECS Cluster**:
   - Go to **ECS** → **Clusters** → **Create cluster**
   - Name: `HRBotCluster`
   - Infrastructure: **AWS Fargate (serverless)**
   - Click **Create**

2. **Create a Task Definition**:
   - Go to **Task definitions** → **Create new task definition**
   - Family: `hr-bot`
   - Container name: `hr-bot`
   - Image: `<ECR_URI>:latest` (from your ECR repository)
   - Port mappings: Container port **8080**, Protocol **TCP**
   - Memory: 512 MB, CPU: 0.25 vCPU (start small, scale up as needed)
   - Environment variables:
     - `GOOGLE_API_KEY`: Your Google Gemini API key
     - `HR_EMAIL`: `hr@company.com` (or your HR email)
     - `REDIS_URL`: `redis://<your-redis>:6379` (if you have Redis)
   - Click **Create**

3. **Create an ECS Service**:
   - Go to **Services** → **Create**
   - Cluster: `HRBotCluster`
   - Task definition: `hr-bot`
   - Service name: `HRBotService`
   - Number of tasks: **1** (scale up later)
   - Click **Create**

### Using AWS CDK (Infrastructure as Code)

See `infrastructure/cdk/stack.py` for CDK definitions. Deploy with:

```bash
cd infrastructure/cdk
cdk bootstrap  # (first time only)
cdk deploy
```

---

## Step 6: Verify Deployment

Once deployment completes, get the public IP or load balancer URL:

```bash
# Get the task's public IP (if using public subnets)
aws ecs list-tasks --cluster HRBotCluster --service-name HRBotService
aws ecs describe-tasks --cluster HRBotCluster --tasks <task-arn>

# Or check your Application Load Balancer (ALB) DNS
aws elbv2 describe-load-balancers
```

Visit the endpoint:

```bash
curl https://<your-endpoint>/health
```

Expected response:

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": 1708877400.123
}
```

---

## Environment Variables (Secrets)

You'll need to configure the following in ECS Task Definition or Parameter Store:

| Variable | Example | Required |
|---|---|---|
| `GOOGLE_API_KEY` | `AIza...` | Yes |
| `HR_EMAIL` | `hr@company.com` | No |
| `AWS_REGION` | `us-east-1` | Yes |
| `REDIS_URL` | `redis://cache.c5.large:6379` | No |
| `DYNAMODB_TABLE` | `hr-bot-memory` | No |
| `LOG_LEVEL` | `info` | No |

### Store Secrets Securely

Use **AWS Secrets Manager** or **Parameter Store**:

```bash
# Secrets Manager
aws secretsmanager create-secret \
  --name /hr-bot/google-api-key \
  --secret-string "AIza..."

# Parameter Store
aws ssm put-parameter \
  --name /hr-bot/google-api-key \
  --value "AIza..." \
  --type SecureString
```

Then reference them in ECS Task Definition:

```json
{
  "name": "GOOGLE_API_KEY",
  "valueFrom": "arn:aws:secretsmanager:us-east-1:123456789:secret:/hr-bot/google-api-key"
}
```

---

## Troubleshooting

### Deployment Hangs

Check ECS task logs:

```bash
aws logs tail /ecs/hr-bot --follow
```

### Image Not Found

Verify ECR repository and image tags:

```bash
aws ecr list-images --repository-name hr-recruitment-bot
```

### Health Check Failing

Manually test the container:

```bash
docker run -it -p 8080:8080 <image-uri>
curl http://localhost:8080/health
```

### GitHub Actions Fails

1. Check **Actions** tab for logs
2. Verify `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` are set in GitHub Secrets
3. Ensure AWS IAM user has `ecr:*`, `ecs:*` permissions

### Scale the Service

```bash
aws ecs update-service \
  --cluster HRBotCluster \
  --service HRBotService \
  --desired-count 3
```

---

## Rollback

If a deployment breaks, revert to the previous image:

```bash
# List recent images in ECR
aws ecr list-images --repository-name hr-recruitment-bot --max-results 10 --query 'imageIds[*]'

# Update ECS service with old image
aws ecs update-service \
  --cluster HRBotCluster \
  --service HRBotService \
  --force-new-deployment \
  # (it will use the last task definition)
```

---

## Cost Optimization

- **Fargate Spot Instances**: Use `FARGATE_SPOT` capacity provider for 70% cost savings
- **Right-size**: Start with 512 MB / 0.25 vCPU; monitor CloudWatch and scale
- **Reserved Capacity**: For sustained traffic, use ECS Capacity Providers with Reserved Instances
- **Log Retention**: Set S3 or CloudWatch log retention to 7–30 days

---

## Next Steps

- Set up CloudWatch dashboards and alarms
- Configure auto-scaling based on CPU/memory
- Add API Gateway for additional routing/auth
- Enable HTTPS with a custom domain using Route 53 + ACM

For more details, see `README.md` and `infrastructure/cdk/stack.py`.
