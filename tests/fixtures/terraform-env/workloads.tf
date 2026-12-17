resource "kubernetes_deployment" "api" {
  metadata {
    name = "api"
  }

  spec {
    template {
      spec {
        init_container {
          name  = "migrate"
          image = "migrate:1"

          env {
            name  = "MIGRATE_MODE"
            value = "up"
          }
        }

        container {
          name  = "api"
          image = "api:1"

          env {
            name  = "PLAIN"
            value = "literal-value"
          }

          env {
            name  = "LEVEL"
            value = var.log_level
          }

          env {
            name = "NODE_IP"
            value_from {
              field_ref {
                field_path = "status.hostIP"
              }
            }
          }

          env {
            name = "CPU_LIMIT"
            value_from {
              resource_field_ref {
                resource = "limits.cpu"
              }
            }
          }

          env {
            name = "ORDER_PORT"
            value_from {
              secret_key_ref {
                name = kubernetes_secret.db["order"].metadata[0].name
                key  = "ORDER_DB_PORT"
              }
            }
          }

          env {
            name = "LEVEL_FROM_MAP"
            value_from {
              config_map_key_ref {
                name = kubernetes_config_map.app.metadata[0].name
                key  = "LOG_LEVEL"
              }
            }
          }

          dynamic "env" {
            for_each = local.tracing ? merge(local.tracing_env, { SW_NAME = "api" }) : {}
            content {
              name  = env.key
              value = env.value
            }
          }

          dynamic "env" {
            for_each = var.extra_env
            content {
              name  = env.key
              value = env.value
            }
          }

          env_from {
            secret_ref {
              name = kubernetes_secret.db["order"].metadata[0].name
            }
          }

          env_from {
            prefix = "APP_"
            config_map_ref {
              name = local.app_config_map
            }
          }

          env_from {
            config_map_ref {
              name = kubernetes_config_map.chart_made.metadata[0].name
            }
          }
        }
      }
    }
  }
}

resource "kubernetes_stateful_set" "store" {
  metadata {
    name = "store"
  }
  spec {
    template {
      spec {
        container {
          name = "store"
          env {
            name  = "ROLE"
            value = "primary"
          }
        }
      }
    }
  }
}

resource "kubernetes_daemon_set_v1" "agent" {
  metadata {
    name = "agent"
  }
  spec {
    template {
      spec {
        container {
          name = "agent"
          env {
            name  = "AGENT_MODE"
            value = "node"
          }
        }
      }
    }
  }
}

resource "kubernetes_cron_job_v1" "nightly" {
  metadata {
    name = "nightly"
  }
  spec {
    job_template {
      spec {
        template {
          spec {
            container {
              name = "job"
              env {
                name  = "SCHEDULE_KIND"
                value = "nightly"
              }
            }
          }
        }
      }
    }
  }
}

resource "kubernetes_job" "per_service" {
  for_each = toset(local.db_services)
  metadata {
    name = "seed-${each.key}"
  }
  spec {
    template {
      spec {
        container {
          name = "seed"
          env {
            name  = "${upper(replace(each.key, "-", "_"))}_SEED"
            value = "seed-${each.key}"
          }
        }
      }
    }
  }
}
