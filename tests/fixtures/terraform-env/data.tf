resource "helm_release" "shared" {
  count = var.independent_db ? 0 : 1
  name  = "shared"
  chart = "./charts/mysql"

  set {
    name  = "mysql.user"
    value = var.db_user
  }
  set_sensitive {
    name  = "mysql.rootPassword"
    value = var.db_password
  }
  values = [file("${path.module}/values/mysql.yaml")]
}

resource "helm_release" "db" {
  for_each = var.independent_db ? toset(local.db_services) : toset([])
  name     = "ts-${each.key}"
  chart    = "./charts/mysql"

  set {
    name  = "mysql.database"
    value = "ts"
  }
  dynamic "set" {
    for_each = var.extra_env
    content {
      name  = set.key
      value = set.value
    }
  }
}

resource "kubernetes_secret" "db" {
  for_each = toset(local.db_services)

  metadata {
    name = "ts-${each.key}-mysql"
  }

  data = {
    "${upper(replace(each.key, "-", "_"))}_DB_HOST"     = local.db_host[each.key]
    "${upper(replace(each.key, "-", "_"))}_DB_PORT"     = "3306"
    "${upper(replace(each.key, "-", "_"))}_DB_USER"     = var.db_user
    "${upper(replace(each.key, "-", "_"))}_DB_PASSWORD" = var.db_password
  }
}

resource "kubernetes_config_map" "app" {
  metadata {
    name = "app-config"
  }

  data = {
    LOG_LEVEL   = "debug"
    API_URL     = "http://fixture-user:fixture-not-a-secret@api.internal/v1"
    CACHE_TOKEN = "fixture-not-a-secret"
    FEATURE_X   = var.log_level
  }
}
