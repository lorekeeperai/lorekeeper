resource "kubernetes_config_map" "settings" {
  metadata {
    name = "settings"
  }
  data = {
    MODE = "child"
  }
}

resource "kubernetes_deployment_v1" "worker" {
  metadata {
    name = "worker"
  }
  spec {
    template {
      spec {
        container {
          name = "worker"
          env_from {
            config_map_ref {
              name = kubernetes_config_map.settings.metadata[0].name
            }
          }
        }
      }
    }
  }
}
