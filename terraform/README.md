# Terraform Infrastructure for AI Knowledge Assistant

This directory contains Terraform configuration to provision the AWS
infrastructure for the AI Knowledge Assistant Django application.

## Architecture

```
Internet
   |
[ALB]  (public subnets)
   |
[EC2 app instances]  (private subnets, behind ALB)
   |      |      |
[RDS PostgreSQL] [ElastiCache Redis] [S3 static/media]
    (private)     (private)
```

Provisioned resources:
- **VPC** with public and private subnets across 2 Availability Zones
- **Internet Gateway** + **NAT Gateway** for public/private subnet routing
- **Application Load Balancer** (public, optional) in front of app instances
- **EC2 Auto Scaling Group** running the Django app (Docker + Gunicorn)
- **RDS PostgreSQL** instance (private, no public access)
- **ElastiCache Redis** cluster (private, Celery broker, multi-AZ + failover)
- **S3 bucket** for static and media files (private access only)
- **AWS Secrets Manager** secrets for DB password and Django SECRET_KEY
- **IAM role** + instance profile for EC2 (least-privilege: S3 bucket only + Secrets Manager read)
- **Security groups** per tier (ALB → app → RDS/Redis)

## Prerequisites

1. **Terraform** >= 1.5.0 installed
2. **AWS credentials** configured via one of:
   - `aws configure` (AWS CLI)
   - Environment variables: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
   - `AWS_PROFILE` environment variable
3. **AMI ID** for your region (required — see `variables.tf` validation)
4. **Container image** built and pushed to a registry (see "Building the Container Image" below)
5. **EC2 key pair** (optional, for SSH access)

## Building the Container Image

The EC2 launch template pulls a container image from a registry. You must
build and push the image before applying Terraform:

```bash
# Build the image
docker build -t sniperai/app:latest .

# Tag for ECR (replace with your account ID and region)
docker tag sniperai/app:latest 123456789012.dkr.ecr.us-east-1.amazonaws.com/sniperai/app:latest

# Push to ECR (you must create the ECR repository first)
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 123456789012.dkr.ecr.us-east-1.amazonaws.com
docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/sniperai/app:latest
```

Set `container_image_uri` in `terraform.tfvars` to the pushed image URI.

## Usage

### 1. Copy the example variables file

```bash
cd terraform
cp terraform.tfvars.example terraform.tfvars
```

Edit `terraform.tfvars` and replace all `REPLACE_WITH_*` placeholders with real values.

### 2. Initialize Terraform

```bash
terraform init
```

### 3. Review the plan

```bash
terraform plan
```

This does NOT create any resources — it only shows what would be created.

### 4. Apply (requires explicit approval)

```bash
terraform apply
```

**WARNING:** This will create real AWS resources that may incur charges.
Do not run this without reviewing the plan and confirming costs.

## Important Security Notes

- **Never commit `terraform.tfvars`** — it contains secrets (DB password, SECRET_KEY).
- **Never hardcode AWS credentials** in `.tf` files. Use the AWS CLI or environment variables.
- **Never place secret values in user_data.** Secrets are retrieved at runtime from AWS Secrets Manager.
- The `.gitignore` already excludes `.env`, `*.tfvars`, and `.terraform/`.
- `db_password` and `secret_key` are validated for minimum length and complexity.
- `ami_id` and `container_image_uri` are required — no empty defaults.
- S3 access uses a least-privilege IAM policy restricted to this project's bucket.
- Secrets Manager secrets are created automatically; EC2 instances read them at runtime.

## Required Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ami_id` | Yes | AMI ID (must match `ami-` pattern) |
| `container_image_uri` | Yes | Container image URI (must contain `/`) |
| `db_password` | Yes | Min 12 chars, mixed case + digits |
| `secret_key` | Yes | Min 32 chars |
| `s3_bucket_name` | Yes | Globally unique bucket name |
| `availability_zones` | No | Empty = auto-derived; or exactly 2 |

## Secrets Management

Two Secrets Manager secrets are always created:
- `{project}-{environment}-db-password` — RDS master password
- `{project}-{environment}-django-secret-key` — Django SECRET_KEY

EC2 instances have least-privilege IAM access to read these secrets at runtime.
Secrets are retrieved in `user_data` via `aws secretsmanager get-secret-value`
and injected into the container environment. Secret values are never written
to user_data or stored as plain-text Terraform outputs.

To use Secrets Manager for secret storage (instead of Terraform variables),
set `use_secrets_manager = true` in `terraform.tfvars`.

## Outputs

After `terraform apply`, run `terraform output` to see:
- `db_endpoint`, `db_port`, `db_name`, `db_username` — RDS connection info
- `redis_endpoint`, `redis_port` — Redis connection info
- `s3_bucket_name` — S3 bucket for static/media
- `alb_dns_name` — Load Balancer DNS name
- `secrets_manager_secret_names` — Secret names in Secrets Manager
- `container_image_uri` — Container image URI used
- `iam_instance_profile_name` — IAM profile for EC2 instances

## Connecting the Application

Set these environment variables on your Django application (EC2, Docker, or Railway):

```bash
export DATABASE_URL="postgres://<user>:<password>@<db-endpoint>:5432/<db-name>"
export CELERY_BROKER_URL="redis://<redis-endpoint>:6379/0"
export CELERY_RESULT_BACKEND="redis://<redis-endpoint>:6379/0"
export SECRET_KEY="<retrieve from Secrets Manager>"
export DEBUG="False"
export AWS_DEFAULT_REGION="<your-region>"
export AWS_S3_BUCKET_NAME="<s3-bucket-name>"
```

## Cleanup

To destroy all resources:

```bash
terraform destroy
```

**WARNING:** This permanently deletes all provisioned resources and data,
including RDS databases and Secrets Manager secrets.

## Files in this directory

| File | Purpose |
|------|---------|
| `versions.tf` | Terraform and AWS provider version constraints |
| `variables.tf` | Input variables (with validation, no secret defaults) |
| `main.tf` | Infrastructure resources (VPC, EC2, RDS, Redis, S3, ALB, IAM, Secrets Manager) |
| `outputs.tf` | Output values (endpoints, URLs, bucket names, secret names) |
| `terraform.tfvars.example` | Example variable values (placeholders only) |
| `README.md` | This documentation |

## Changes from Initial Version

1. Removed duplicate `block_public_acls` in S3 public access block
2. `availability_zones` now auto-derived via `aws_availability_zones` data source when empty; requires exactly 2 if specified
3. `ami_id` is required with AMI ID format validation (no empty default)
4. `db_password` is required with length and complexity validation (no empty password)
5. `container_image_uri` is required for EC2 image deployment (no assumed local image)
6. Runtime secrets retrieved from AWS Secrets Manager (no undefined shell variables in user_data)
7. Least-privilege S3 IAM policy (replaced AmazonS3FullAccess)
8. `use_secrets_manager` implemented — Secrets Manager secrets always created, EC2 has read access
9. Redis replication group: automatic_failover and multi_az enabled for all environments
10. ALB health check targets `/admin/` (real Django endpoint)
11. EC2 user_data retrieves all RDS, Redis, S3, and Django settings at runtime
