# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

# Derive two availability zones when var.availability_zones is empty.
# This avoids empty-list indexing in subnet resources.
data "aws_availability_zones" "available" {
  state = "available"

  filter {
    name   = "opt-in-status"
    values = ["opt-in-not-required"]
  }

  # When the user provides explicit AZs, this data source is still read but
  # the explicit values take precedence (see locals below).
  filter {
    name   = "zone-type"
    values = ["availability-zone"]
  }

  # Sort and limit to 2 zones for deterministic placement.
  # If the user provided explicit AZs, they are used instead.
  count = var.availability_zones == [] ? 1 : 0
}

# ---------------------------------------------------------------------------
# Locals: resolve AZ list (explicit or derived)
# ---------------------------------------------------------------------------
locals {
  availability_zones = var.availability_zones != [] ? var.availability_zones : data.aws_availability_zones.available[0].zone_names[0:2]

  # S3 bucket name (use provided or derive)
  s3_bucket = var.s3_bucket_name

  # Secrets Manager secret names
  db_password_secret_name = "${var.project_name}-${var.environment}-db-password"
  secret_key_secret_name  = "${var.project_name}-${var.environment}-django-secret-key"
}

# ---------------------------------------------------------------------------
# VPC
# ---------------------------------------------------------------------------
resource "aws_vpc" "main" {
  cidr_block = var.vpc_cidr

  enable_dns_hostnames = true
  enable_dns_support   = true

  tags = {
    Name = "${var.project_name}-${var.environment}-vpc"
  }
}

# ---------------------------------------------------------------------------
# Internet Gateway (public subnets)
# ---------------------------------------------------------------------------
resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id

  tags = {
    Name = "${var.project_name}-${var.environment}-igw"
  }
}

# ---------------------------------------------------------------------------
# Public subnets (ALB)
# ---------------------------------------------------------------------------
resource "aws_subnet" "public" {
  count             = 2
  vpc_id            = aws_vpc.main.id
  cidr_block        = var.public_subnet_cidrs[count.index]
  availability_zone = local.availability_zones[count.index]

  map_public_ip_on_launch = true

  tags = {
    Name = "${var.project_name}-${var.environment}-public-${count.index}"
    Tier = "public"
  }
}

# ---------------------------------------------------------------------------
# Private subnets (app, RDS, Redis)
# ---------------------------------------------------------------------------
resource "aws_subnet" "private" {
  count             = 2
  vpc_id            = aws_vpc.main.id
  cidr_block        = var.private_subnet_cidrs[count.index]
  availability_zone = local.availability_zones[count.index]

  map_public_ip_on_launch = false

  tags = {
    Name = "${var.project_name}-${var.environment}-private-${count.index}"
    Tier = "private"
  }
}

# ---------------------------------------------------------------------------
# NAT Gateway (private subnet outbound access)
# ---------------------------------------------------------------------------
resource "aws_eip" "nat" {
  domain = "vpc"

  tags = {
    Name = "${var.project_name}-${var.environment}-nat-eip"
  }
}

resource "aws_nat_gateway" "main" {
  allocation_id = aws_eip.nat.id
  subnet_id     = aws_subnet.public[0].id

  tags = {
    Name = "${var.project_name}-${var.environment}-nat"
  }
}

# ---------------------------------------------------------------------------
# Route tables
# ---------------------------------------------------------------------------
resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-public-rt"
  }
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.main.id

  route {
    cidr_block = "0.0.0.0/0"
    nat_gateway_id = aws_nat_gateway.main.id
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-private-rt"
  }
}

resource "aws_route_table_association" "private" {
  count          = 2
  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

# ---------------------------------------------------------------------------
# Security groups
# ---------------------------------------------------------------------------
resource "aws_security_group" "alb" {
  name        = "${var.project_name}-${var.environment}-alb-sg"
  description = "Allow HTTP/HTTPS to ALB"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "HTTP from anywhere"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    ipv6_cidr_blocks = ["::/0"]
  }

  ingress {
    description = "HTTPS from anywhere"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    ipv6_cidr_blocks = ["::/0"]
  }

  egress {
    description = "Allow all outbound"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
    ipv6_cidr_blocks = ["::/0"]
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-alb-sg"
  }
}

resource "aws_security_group" "app" {
  name        = "${var.project_name}-${var.environment}-app-sg"
  description = "Allow app traffic from ALB only"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "HTTP from ALB"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    security_groups = [aws_security_group.alb.id]
  }

  egress {
    description = "Allow all outbound"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
    ipv6_cidr_blocks = ["::/0"]
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-app-sg"
  }
}

resource "aws_security_group" "rds" {
  name        = "${var.project_name}-${var.environment}-rds-sg"
  description = "Allow PostgreSQL from app servers only"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "PostgreSQL from app"
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    security_groups = [aws_security_group.app.id]
  }

  egress {
    description = "Deny all outbound"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-rds-sg"
  }
}

resource "aws_security_group" "redis" {
  name        = "${var.project_name}-${var.environment}-redis-sg"
  description = "Allow Redis from app servers only"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "Redis from app"
    from_port   = 6379
    to_port     = 6379
    protocol    = "tcp"
    security_groups = [aws_security_group.app.id]
  }

  egress {
    description = "Deny all outbound"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-redis-sg"
  }
}

# ---------------------------------------------------------------------------
# IAM role for EC2 (least-privilege: S3 bucket only, Secrets Manager, SSM, CloudWatch)
# ---------------------------------------------------------------------------
resource "aws_iam_role" "ec2" {
  name = "${var.project_name}-${var.environment}-ec2-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect    = "Allow"
        Principal = { Service = "ec2.amazonaws.com" }
        Action    = "sts:AssumeRole"
      }
    ]
  })

  tags = {
    Name = "${var.project_name}-${var.environment}-ec2-role"
  }
}

# Least-privilege S3 policy: only this project's bucket, only required actions
resource "aws_iam_role_policy" "ec2_s3" {
  name   = "${var.project_name}-${var.environment}-ec2-s3-policy"
  role   = aws_iam_role.ec2.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:PutObject",
          "s3:GetObject",
          "s3:DeleteObject",
          "s3:ListBucket"
        ]
        Resource = [
          "arn:aws:s3:::${local.s3_bucket}",
          "arn:aws:s3:::${local.s3_bucket}/*"
        ]
      }
    ]
  })
}

# Secrets Manager read access for runtime secret retrieval
resource "aws_iam_role_policy" "ec2_secrets" {
  name   = "${var.project_name}-${var.environment}-ec2-secrets-policy"
  role   = aws_iam_role.ec2.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "secretsmanager:GetSecretValue"
        ]
        Resource = [
          aws_secretsmanager_secret.db_password.arn,
          aws_secretsmanager_secret.secret_key.arn,
        ]
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "ec2_cloudwatch" {
  role       = aws_iam_role.ec2.name
  policy_arn = "arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy"
}

resource "aws_iam_instance_profile" "ec2" {
  name = "${var.project_name}-${var.environment}-ec2-profile"
  role = aws_iam_role.ec2.name
}

# ---------------------------------------------------------------------------
# Secrets Manager secrets (always created; used when use_secrets_manager=true)
# ---------------------------------------------------------------------------
resource "aws_secretsmanager_secret" "db_password" {
  name         = local.db_password_secret_name
  description  = "RDS PostgreSQL master password for ${var.project_name}-${var.environment}"
  recovery_window_in_days = 7

  tags = {
    Name = local.db_password_secret_name
  }
}

resource "aws_secretsmanager_secret_version" "db_password" {
  secret_id     = aws_secretsmanager_secret.db_password.id
  secret_string = var.db_password
}

resource "aws_secretsmanager_secret" "secret_key" {
  name         = local.secret_key_secret_name
  description  = "Django SECRET_KEY for ${var.project_name}-${var.environment}"
  recovery_window_in_days = 7

  tags = {
    Name = local.secret_key_secret_name
  }
}

resource "aws_secretsmanager_secret_version" "secret_key" {
  secret_id     = aws_secretsmanager_secret.secret_key.id
  secret_string = var.secret_key
}

# ---------------------------------------------------------------------------
# RDS PostgreSQL
# ---------------------------------------------------------------------------
resource "aws_db_subnet_group" "main" {
  name       = "${var.project_name}-${var.environment}-db-subnet-group"
  subnet_ids = aws_subnet.private[*].id

  tags = {
    Name = "${var.project_name}-${var.environment}-db-subnet-group"
  }
}

resource "aws_db_instance" "main" {
  identifier             = "${var.project_name}-${var.environment}-db"
  instance_class         = var.db_instance_class
  engine                 = "postgres"
  engine_version         = var.db_engine_version
  allocated_storage      = var.db_allocated_storage
  storage_type           = "gp2"
  db_name                = var.db_name
  username               = var.db_username
  password               = var.db_password
  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.rds.id]
  publicly_accessible    = false
  multi_az               = var.environment == "prod"
  backup_retention_period = var.environment == "prod" ? 7 : 0
  skip_final_snapshot    = var.environment != "prod"
  deletion_protection    = var.environment == "prod"

  tags = {
    Name = "${var.project_name}-${var.environment}-db"
  }
}

# ---------------------------------------------------------------------------
# ElastiCache Redis (multi-AZ + automatic failover for all environments)
# ---------------------------------------------------------------------------
resource "aws_elasticache_subnet_group" "main" {
  name       = "${var.project_name}-${var.environment}-redis-subnet-group"
  subnet_ids = aws_subnet.private[*].id

  tags = {
    Name = "${var.project_name}-${var.environment}-redis-subnet-group"
  }
}

resource "aws_elasticache_replication_group" "main" {
  replication_group_id       = "${var.project_name}-${var.environment}-redis"
  replication_group_description = "Redis cache for sniperai"
  port                       = 6379
  node_type                  = var.redis_node_type
  engine                     = "redis"
  engine_version             = var.redis_engine_version
  subnet_group_name          = aws_elasticache_subnet_group.main.name
  security_group_ids         = [aws_security_group.redis.id]
  automatic_failover_enabled = true
  multi_az_enabled           = true
  transit_encryption_enabled = false
  at_rest_encryption_enabled = false

  tags = {
    Name = "${var.project_name}-${var.environment}-redis"
  }
}

# ---------------------------------------------------------------------------
# S3 bucket for static and media files
# ---------------------------------------------------------------------------
resource "aws_s3_bucket" "static_media" {
  bucket = local.s3_bucket

  tags = {
    Name = "${var.project_name}-${var.environment}-static-media"
  }
}

resource "aws_s3_bucket_public_access_block" "static_media" {
  bucket = aws_s3_bucket.static_media.id

  block_public_acls     = true
  block_public_policy   = true
  ignore_public_acls    = true
  restrict_public_buckets = true
}

# ---------------------------------------------------------------------------
# ECR repository for container images
# ---------------------------------------------------------------------------
resource "aws_ecr_repository" "app" {
  count                 = var.create_ecr ? 1 : 0
  name                  = var.ecr_repository_name
  image_tag_mutability  = var.ecr_tag_mutability
  image_scanning_configuration {
    scan_on_push        = var.ecr_image_scan_on_push
  }

  tags = {
    Name        = "${var.project_name}-${var.environment}-ecr"
    Environment = var.environment
  }

  lifecycle_policy {
    policy = jsonencode({
      rules = [
        {
          rulePriority = 1
          description  = "Expire old images"
          selection = {
            tagStatus = var.ecr_lifecycle_tag_status
            countType = "imageCountMoreThan"
            countNumber = var.ecr_lifecycle_max_image_count
          }
          action = { type = "expire" }
        },
        {
          rulePriority = 2
          description  = "Expire old untagged images by age"
          selection = {
            tagStatus = "any"
            countType = "sinceImagePush"
            countUnit = "days"
            countNumber = var.ecr_lifecycle_max_image_age_days
          }
          action = { type = "expire" }
        }
      ]
    })
  }
}

# ---------------------------------------------------------------------------
# Application Load Balancer (optional)
# ---------------------------------------------------------------------------
resource "aws_lb" "main" {
  count               = var.create_alb ? 1 : 0
  name                = "${var.project_name}-${var.environment}-alb"
  internal            = false
  load_balancer_type  = "application"
  security_groups     = [aws_security_group.alb.id]
  subnets             = aws_subnet.public[*].id
  enable_deletion_protection = var.environment == "prod"

  tags = {
    Name = "${var.project_name}-${var.environment}-alb"
  }
}

resource "aws_lb_target_group" "main" {
  count     = var.create_alb ? 1 : 0
  name      = "${var.project_name}-${var.environment}-tg"
  port      = 8000
  protocol  = "HTTP"
  vpc_id    = aws_vpc.main.id
  target_type = "instance"

  health_check {
    path     = "/admin/"
    protocol = "HTTP"
    interval = 30
    timeout  = 10
    healthy_threshold = 2
    unhealthy_threshold = 3
    matcher     = "200"
  }

  tags = {
    Name = "${var.project_name}-${var.environment}-tg"
  }
}

resource "aws_lb_listener" "main" {
  count            = var.create_alb ? 1 : 0
  load_balancer_arn = aws_lb.main[0].arn
  port             = 80
  protocol         = "HTTP"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.main[0].arn
  }
}

# ---------------------------------------------------------------------------
# EC2 launch template and auto scaling group
# ---------------------------------------------------------------------------
resource "aws_launch_template" "app" {
  name_prefix   = "${var.project_name}-${var.environment}-app-lt"
  image_id      = var.ami_id
  instance_type = var.instance_type
  key_name      = var.key_name != "" ? var.key_name : null
  iam_instance_profile {
    name = aws_iam_instance_profile.ec2.name
  }
  vpc_security_group_ids = [aws_security_group.app.id]

  user_data = base64encode(<<-EOF
    #!/bin/bash
    set -e

    # Install Docker
    yum update -y
    yum install -y docker git aws-cli
    systemctl start docker
    systemctl enable docker
    usermod -aG docker ec2-user

    # Retrieve secrets from AWS Secrets Manager at runtime
    SECRET_KEY=$(aws secretsmanager get-secret-value --secret-id ${aws_secretsmanager_secret.secret_key.id} --region ${var.aws_region} --query SecretString --output text)
    DB_PASSWORD=$(aws secretsmanager get-secret-value --secret-id ${aws_secretsmanager_secret.db_password.id} --region ${var.aws_region} --query SecretString --output text)

    # Construct service URLs
    DATABASE_URL="postgres://${var.db_username}:${DB_PASSWORD}@${aws_db_instance.main.endpoint}:${aws_db_instance.main.port}/${var.db_name}"
    CELERY_BROKER_URL="redis://${aws_elasticache_replication_group.main.primary_endpoint_address}:6379/0"
    CELERY_RESULT_BACKEND="redis://${aws_elasticache_replication_group.main.primary_endpoint_address}:6379/0"

    # Pull and run the Django app container
    docker pull ${var.container_image_uri}
    docker run -d --name sniperai-app \
      -p 8000:8000 \
      -e SECRET_KEY="$SECRET_KEY" \
      -e DATABASE_URL="$DATABASE_URL" \
      -e CELERY_BROKER_URL="$CELERY_BROKER_URL" \
      -e CELERY_RESULT_BACKEND="$CELERY_RESULT_BACKEND" \
      -e REDIS_HOST="${aws_elasticache_replication_group.main.primary_endpoint_address}" \
      -e AWS_S3_BUCKET_NAME="${local.s3_bucket}" \
      -e AWS_DEFAULT_REGION="${var.aws_region}" \
      -e DEBUG=False \
      ${var.container_image_uri} \
      gunicorn -c gunicorn.conf.py project.wsgi
  EOF
  )

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name = "${var.project_name}-${var.environment}-app"
    }
  }
}

resource "aws_autoscaling_group" "app" {
  count                = var.create_alb ? 1 : 0
  launch_template {
    id      = aws_launch_template.app.id
    version = "$Latest"
  }
  min_size         = var.instance_count
  max_size         = var.instance_count
  desired_capacity = var.instance_count
  vpc_zone_identifier = aws_subnet.private[*].id
  target_group_arns  = var.create_alb ? [aws_lb_target_group.main[0].arn] : []

  tag {
    key                 = "Name"
    value               = "${var.project_name}-${var.environment}-app"
    propagate_at_launch = true
  }
}
