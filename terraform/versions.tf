terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
  # Credentials are NOT hardcoded. Provide them via:
  #   - AWS CLI configured profile (export AWS_PROFILE=...)
  #   - Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
  #   - IAM instance role when running on EC2
  default_tags {
    tags = {
      Project = "ai-knowledge-assistant"
      ManagedBy = "terraform"
    }
  }
}
