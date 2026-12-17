# The database identity table and its two content rules, one resource
# per case. Line numbers are asserted nowhere; names are.

variable "env" {
  default = "prod"
}

variable "chart" {
  default = "mysql"
}

variable "sessions_auth_token" {
  sensitive = true
}

# --- the table: the identifier attribute of each managed database type ---------------

resource "aws_db_instance" "orders" {
  identifier                          = "orders-db"
  engine                              = "mysql"
  instance_class                      = "db.t3.micro"
  storage_encrypted                   = true
  iam_database_authentication_enabled = true
  performance_insights_enabled        = true
  performance_insights_kms_key_id     = "alias/rds-insights-cmk"
}

resource "aws_db_instance" "interpolated" {
  # Evaluated, not declared: a plan names it, source does not.
  identifier                      = "${var.env}-orders"
  storage_encrypted               = true
  performance_insights_enabled    = true
  performance_insights_kms_key_id = "alias/rds-insights-cmk"
}

resource "aws_rds_cluster" "analytics" {
  cluster_identifier                  = "analytics"
  storage_encrypted                   = true
  iam_database_authentication_enabled = true
  kms_key_id                          = "alias/analytics-cmk"
}

resource "aws_rds_cluster_instance" "analytics_1" {
  identifier                      = "analytics-1"
  cluster_identifier              = aws_rds_cluster.analytics.id
  performance_insights_enabled    = true
  performance_insights_kms_key_id = "alias/rds-insights-cmk"
}

resource "aws_elasticache_replication_group" "sessions" {
  replication_group_id       = "sessions"
  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
  kms_key_id                 = "alias/sessions-cmk"
  auth_token                 = var.sessions_auth_token
}

resource "google_sql_database_instance" "billing" {
  name             = "billing-sql"
  database_version = "POSTGRES_15"
}

resource "azurerm_postgresql_flexible_server" "ledger" {
  name = "ledger-pg"
}

# --- the chart rule: a Helm release of a database chart --------------------------

resource "helm_release" "tsdb" {
  name  = "tsdb"
  chart = "${path.module}/charts/mysql"
}

resource "helm_release" "cache" {
  name       = "cache"
  repository = "https://charts.bitnami.com/bitnami"
  chart      = "redis"
}

resource "helm_release" "search" {
  name  = "search"
  chart = "oci://registry-1.docker.io/bitnamicharts/elasticsearch"
}

resource "helm_release" "queue" {
  # A topic broker, not a database: a service only.
  name  = "queue"
  chart = "${path.module}/charts/rabbitmq"
}

resource "helm_release" "whole" {
  # The chart is entirely an expression: nothing names it.
  name  = "whole"
  chart = var.chart
}

resource "helm_release" "service_mysql" {
  for_each = toset(["order", "travel"])
  name     = "ts-${each.key}"
  chart    = "${path.module}/charts/mysql"
}

# --- the Service rule: a Kubernetes Service fronting a database -------------------

resource "kubernetes_service" "orders_mysql" {
  metadata {
    name = "orders-mysql"
  }
  spec {
    port {
      port = 13306
    }
  }
}

resource "kubernetes_service_v1" "ledger" {
  metadata {
    name = "ledger"
  }
  spec {
    port {
      name = "http"
      port = 8080
    }
    port {
      name = "pg"
      port = 5432
    }
  }
}

resource "kubernetes_service" "web" {
  metadata {
    name = "web-service"
  }
  spec {
    port {
      port = 8080
    }
  }
}

resource "kubernetes_service" "pay_mysql" {
  metadata {
    name = "ts-${var.env}-mysql"
  }
  spec {
    port {
      port = 3306
    }
  }
}
