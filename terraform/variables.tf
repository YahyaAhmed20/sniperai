# ---------------------------------------------------------------------------
# AWS Region
# ---------------------------------------------------------------------------
variable "aws_region" {
  description = "AWS region for all resources"
  type        = string
  default     = "us-east-1"
}

# ---------------------------------------------------------------------------
# Project / environment naming
# ---------------------------------------------------------------------------
variable "project_name" {
  description = "Prefix used for all resource names"
  type        = string
  default     = "sniperai"
}

variable "environment" {
  description = "Environment tag (dev, staging, prod)"
  type        = string
  default     = "dev"
  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be one of: dev, staging, prod."
  }
}

# ---------------------------------------------------------------------------
# VPC and networking
# ---------------------------------------------------------------------------
variable "vpc_cidr" {
  description = "CIDR block for the VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "public_subnet_cidrs" {
  description = "CIDR blocks for public subnets (ALB)"
  type        = list(string)
  default     = ["10.0.1.0/24", "10.0.2.0/24"]
}

variable "private_subnet_cidrs" {
  description = "CIDR blocks for private subnets (app, RDS, Redis)"
  type        = list(string)
  default     = ["10.0.10.0/24", "10.0.20.0/24"]
}

variable "availability_zones" {
  description = "Availability zones to use. If empty, two AZs are derived automatically via aws_availability_zones data source."
  type        = list(string)
  default     = []
  validation {
    condition     = length(var.availability_zones) == 0 || length(var.availability_zones) == 2
    error_message = "availability_zones must be empty (auto-derived) or contain exactly 2 zones."
  }
}

# ---------------------------------------------------------------------------
# EC2 application server
# ---------------------------------------------------------------------------
variable "instance_type" {
  description = "EC2 instance type for the Django application"
  type        = string
  default     = "t3.medium"
}

variable "instance_count" {
  description = "Number of EC2 application instances"
  type        = number
  default     = 2
  validation {
    condition     = var.instance_count >= 1
    error_message = "instance_count must be at least 1."
  }
}

variable "ami_id" {
  description = "AMI ID for the application instances (Docker host). Required. Must be a valid AMI ID (ami-...)."
  type        = string
  validation {
    condition     = can(regex("^ami-[0-9a-f]+$", var.ami_id))
    error_message = "ami_id is required and must be a valid AMI ID (e.g., ami-0c101f26f147fa7fd)."
  }
}

variable "key_name" {
  description = "EC2 key pair name for SSH access (optional)"
  type        = string
  default     = ""
}

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------
variable "container_image_uri" {
  description = "Container image URI for the Django application (e.g., 123456789012.dkr.ecr.us-east-1.amazonaws.com/sniperai/app:latest). Required."
  type        = string
  validation {
    condition     = length(var.container_image_uri) > 0 && contains(var.container_image_uri, "/")
    error_message = "container_image_uri is required and must be a valid image URI (e.g., ECR or Docker Hub path)."
  }
}

# ---------------------------------------------------------------------------
# RDS PostgreSQL
# ---------------------------------------------------------------------------
variable "db_instance_class" {
  description = "RDS instance class"
  type        = string
  default     = "db.t3.micro"
}

variable "db_allocated_storage" {
  description = "RDS allocated storage in GB"
  type        = number
  default     = 20
}

variable "db_engine_version" {
  description = "PostgreSQL engine version"
  type        = string
  default     = "15.7"
}

variable "db_name" {
  description = "Database name"
  type        = string
  default     = "sniperai"
}

variable "db_username" {
  description = "Database master username"
  type        = string
  default     = "postgres"
}

variable "db_password" {
  description = "Database master password. Required. Must be at least 12 characters with mixed case, digits, and special characters. Never commit to version control."
  type        = string
  sensitive   = true
  validation {
    condition     = length(var.db_password) >= 12
    error_message = "db_password is required and must be at least 12 characters long."
  }
  validation {
    condition     = can(regex(".*[a-z].*", var.db_password)) && can(regex(".*[A-Z].*", var.db_password)) && can(regex(".*[0-9].*", var.db_password))
    error_message = "db_password must contain at least one lowercase letter, one uppercase letter, and one digit."
  }
}

# ---------------------------------------------------------------------------
# ElastiCache Redis
# ---------------------------------------------------------------------------
variable "redis_node_type" {
  description = "ElastiCache node type"
  type        = string
  default     = "cache.t3.micro"
}

variable "redis_engine_version" {
  description = "Redis engine version"
  type        = string
  default     = "7.x"
}

# ---------------------------------------------------------------------------
# S3 bucket
# ---------------------------------------------------------------------------
variable "s3_bucket_name" {
  description = "S3 bucket name for static and media files (must be globally unique). Required."
  type        = string
  validation {
    condition     = length(var.s3_bucket_name) > 0
    error_message = "s3_bucket_name is required and must not be empty."
  }
}

# ---------------------------------------------------------------------------
# Application settings
# ---------------------------------------------------------------------------
variable "gunicorn_workers" {
  description = "Number of Gunicorn worker processes"
  type        = number
  default     = 2
}

variable "gunicorn_bind" {
  description = "Gunicorn bind address"
  type        = string
  default     = "0.0.0.0:8000"
}

# ---------------------------------------------------------------------------
# ALB
# ---------------------------------------------------------------------------
variable "create_alb" {
  description = "Whether to create an Application Load Balancer"
  type        = bool
  default     = true
}

# ---------------------------------------------------------------------------
# Secrets management
# ---------------------------------------------------------------------------
variable "use_secrets_manager" {
  description = "If true, DB password and SECRET_KEY are stored in AWS Secrets Manager. If false, they are passed as Terraform variables (still required, still sensitive)."
  type        = bool
  default     = false
}

variable "secret_key" {
  description = "Django SECRET_KEY. Required. Must be at least 32 characters. Never commit to version control."
  type        = string
  sensitive   = true
  validation {
    condition     = length(var.secret_key) >= 32
    error_message = "secret_key is required and must be at least 32 characters long."
  }
}

# ---------------------------------------------------------------------------
# ECR
# ---------------------------------------------------------------------------
variable "create_ecr" {
  description = "Whether to create an ECR repository for container images"
  type        = bool
  default     = true
}

variable "ecr_repository_name" {
  description = "Name of the ECR repository for container images"
  type        = string
  default     = "sniperai/app"
}

variable "ecr_tag_mutability" {
  description = "Tag mutability setting for ECR repository (IMMUTABLE or MUTABLE)"
  type        = string
  default     = "IMMUTABLE"
  validation {
    condition     = contains(["IMMUTABLE", "MUTABLE"], var.ecr_tag_mutability)
    error_message = "ecr_tag_mutability must be either 'IMMUTABLE' or 'MUTABLE'."
  }
}

variable "ecr_image_scan_on_push" {
  description = "Whether to enable image scanning on push to ECR"
  type        = bool
  default     = true
}

variable "ecr_lifecycle_max_image_age_days" {
  description = "Maximum age in days for ECR images before lifecycle expiration"
  type        = number
  default     = 30
}

variable "ecr_lifecycle_max_image_count" {
  description = "Maximum number of images to retain in ECR before lifecycle expiration"
  type        = number
  default     = 10
}

variable "ecr_lifecycle_tag_status" {
  description = "Tag status for ECR lifecycle policy (any, tagged, untagged)"
  type        = string
  default     = "any"
  validation {
    condition     = contains(["any", "tagged", "untagged"], var.ecr_lifecycle_tag_status)
    error_message = "ecr_lifecycle_tag_status must be one of: any, tagged, untagged."
  }
}
