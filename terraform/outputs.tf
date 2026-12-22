# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

output "vpc_id" {
  description = "ID of the VPC"
  value       = aws_vpc.main.id
}

output "vpc_cidr" {
  description = "CIDR block of the VPC"
  value       = aws_vpc.main.cidr_block
}

output "public_subnet_ids" {
  description = "IDs of public subnets"
  value       = aws_subnet.public[*].id
}

output "private_subnet_ids" {
  description = "IDs of private subnets"
  value       = aws_subnet.private[*].id
}

output "db_endpoint" {
  description = "RDS PostgreSQL endpoint"
  value       = aws_db_instance.main.endpoint
}

output "db_port" {
  description = "RDS PostgreSQL port"
  value       = aws_db_instance.main.port
}

output "db_name" {
  description = "RDS database name"
  value       = aws_db_instance.main.db_name
}

output "db_username" {
  description = "RDS database master username"
  value       = var.db_username
}

output "redis_endpoint" {
  description = "ElastiCache Redis primary endpoint"
  value       = aws_elasticache_replication_group.main.primary_endpoint_address
}

output "redis_port" {
  description = "ElastiCache Redis port"
  value       = 6379
}

output "s3_bucket_name" {
  description = "S3 bucket name for static and media files"
  value       = aws_s3_bucket.static_media.bucket
}

output "ecr_repository_url" {
  description = "URL of the ECR repository for container images"
  value       = length(aws_ecr_repository.app) > 0 ? aws_ecr_repository.app[0].repository_url : null
}

output "ecr_repository_name" {
  description = "Name of the ECR repository"
  value       = length(aws_ecr_repository.app) > 0 ? aws_ecr_repository.app[0].name : null
}

output "alb_dns_name" {
  description = "DNS name of the Application Load Balancer"
  value       = var.create_alb ? aws_lb.main[0].dns_name : null
}

output "app_security_group_id" {
  description = "Security group ID for application instances"
  value       = aws_security_group.app.id
}

output "iam_instance_profile_name" {
  description = "IAM instance profile name for EC2 app instances"
  value       = aws_iam_instance_profile.ec2.name
}

output "secrets_manager_secret_names" {
  description = "Names of secrets stored in AWS Secrets Manager"
  value = {
    db_password = aws_secretsmanager_secret.db_password.name
    secret_key  = aws_secretsmanager_secret.secret_key.name
  }
}

output "container_image_uri" {
  description = "Container image URI used for the Django application"
  value       = var.container_image_uri
}
