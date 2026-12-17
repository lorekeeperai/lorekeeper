terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
  backend "s3" {}
}

provider "aws" {
  region = var.region
}

variable "region" {
  type        = string
  description = "AWS region"
  default     = "us-east-1"
}

locals {
  name_prefix = "${var.env}-payments"
  tags        = merge(var.tags, { Component = "payments" })
}

# The main VPC
resource "aws_vpc" "main" {
  cidr_block = var.cidr
  tags       = local.tags
}

resource "aws_subnet" "private" {
  for_each   = toset(var.azs)
  vpc_id     = aws_vpc.main.id
  cidr_block = cidrsubnet(aws_vpc.main.cidr_block, 8, index(var.azs, each.key))
  depends_on = [aws_vpc.main]
}

data "aws_ami" "al2023" {
  most_recent = true
  filter {
    name   = "name"
    values = ["al2023-ami-*"]
  }
}

resource "aws_instance" "web" {
  count         = 2
  ami           = data.aws_ami.al2023.id
  subnet_id     = values(aws_subnet.private)[count.index % length(aws_subnet.private)].id
  user_data     = <<-EOT
    #!/bin/bash
    echo ${local.name_prefix}
  EOT
  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required"
  }
  root_block_device {
    encrypted = true
  }
  dynamic "ebs_block_device" {
    for_each = var.disks
    content {
      device_name = ebs_block_device.value.name
      encrypted   = true
    }
  }
}

resource "aws_sqs_queue" "orders" {
  name                    = "${local.name_prefix}-orders"
  sqs_managed_sse_enabled = true
}

resource "aws_sns_topic_subscription" "orders_sub" {
  topic_arn = aws_sns_topic.order_events.arn
  protocol  = "sqs"
  endpoint  = aws_sqs_queue.orders.arn
}

resource "aws_sns_topic" "order_events" {
  name              = "order-events"
  kms_master_key_id = "alias/aws/sns"
}

resource "aws_ecs_service" "payments" {
  name            = "payment-service"
  task_definition = aws_ecs_task_definition.payments.arn
}

resource "aws_ecs_task_definition" "payments" {
  family                = "payments"
  container_definitions = jsonencode([{ name = "payments", image = "ecr/payments:1.2", readonlyRootFilesystem = true }])
}

output "vpc_id" {
  value       = aws_vpc.main.id
  description = "The VPC id"
}

moved {
  from = aws_vpc.old
  to   = aws_vpc.main
}
