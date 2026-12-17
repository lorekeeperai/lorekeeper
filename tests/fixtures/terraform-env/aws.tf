resource "aws_ssm_parameter" "db_password" {
  name   = "/app/db/password"
  type   = "SecureString"
  value  = var.db_password
  key_id = "alias/app-cmk"
}

resource "aws_ecs_task_definition" "web" {
  family = "web"
  container_definitions = jsonencode([
    {
      name                   = "web"
      image                  = "web:1"
      readonlyRootFilesystem = true
      environment = [
        { name = "WEB_PORT", value = "8080" },
        { name = "WEB_LEVEL", value = var.log_level },
      ]
      secrets = [
        { name = "WEB_DB_PASSWORD", valueFrom = aws_ssm_parameter.db_password.arn },
        { name = "WEB_API_KEY", valueFrom = "/web/api" },
      ]
    },
  ])
}

resource "aws_ecs_task_definition" "batch" {
  family                = "batch"
  container_definitions = file("${path.module}/batch.json")
}

resource "aws_lambda_function" "handler" {
  function_name = "handler"
  role          = var.lambda_role
  handler       = "index.handler"
  runtime       = "nodejs20.x"

  environment {
    variables = {
      TABLE_NAME = "orders"
      STAGE      = var.log_level
      DB_PASS    = var.db_password
    }
  }
}
