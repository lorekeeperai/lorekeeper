locals {
  db_services = ["order", "food-delivery"]

  app_config_map = kubernetes_config_map.app.metadata[0].name

  db_host = {
    for s in local.db_services :
    s => var.independent_db ? "${helm_release.db[s].name}-leader" : "${one(helm_release.shared).name}-leader"
  }

  tracing = var.tracing == "skywalking"
  tracing_env = {
    SW_BACKEND = "collector:11800"
    SW_LOG     = "on"
  }
}
