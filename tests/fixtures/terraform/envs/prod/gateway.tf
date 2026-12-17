# An HTTP API in front of a Lambda. The route is a contract a code caller can
# address: `GET /orders` on `orders.acme.internal`.
resource "aws_apigatewayv2_api" "orders" {
  name          = "orders-api"
  protocol_type = "HTTP"
}

resource "aws_apigatewayv2_domain_name" "orders" {
  domain_name = "orders.acme.internal"
}

resource "aws_apigatewayv2_route" "get_orders" {
  api_id             = aws_apigatewayv2_api.orders.id
  route_key          = "GET /orders"
  target             = "integrations/${aws_apigatewayv2_integration.orders.id}"
  authorization_type = "AWS_IAM"
}

resource "aws_apigatewayv2_route" "proxy" {
  api_id             = aws_apigatewayv2_api.orders.id
  route_key          = "ANY /{proxy+}"
  target             = "integrations/${aws_apigatewayv2_integration.orders.id}"
  authorization_type = "AWS_IAM"
}

# `$default` and the websocket routes are not addressable contracts.
resource "aws_apigatewayv2_route" "fallback" {
  api_id             = aws_apigatewayv2_api.orders.id
  route_key          = "$default"
  authorization_type = "AWS_IAM"
}

resource "aws_apigatewayv2_integration" "orders" {
  api_id          = aws_apigatewayv2_api.orders.id
  integration_uri = aws_lambda_function.orders.invoke_arn
}

resource "aws_lambda_function" "orders" {
  function_name = "orders-handler"
  handler       = "app.handler"
}

resource "kubernetes_deployment" "reviews" {
  metadata {
    name = "reviews-api"
  }
}

# --- the other resources that own a hostname -----------------------------------------
# One of each, declared as `declares["gateway"]` under TD26: the hostname is the
# identity, never a path, an id or an ARN. Interpolated and wildcard members, the
# paths, the backends and the record types that are not HTTP identities are here
# to be skipped.

resource "kubernetes_ingress_v1" "trainticket" {
  metadata {
    name = "trainticket"
  }
  spec {
    rule {
      host = "api.trainticket.example"
      http {
        path {
          path = "/api/v1/orderservice"
          backend {
            service {
              name = "ts-order-service"
              port {
                number = 12031
              }
            }
          }
        }
      }
    }
    rule {
      host = "admin.trainticket.example"
    }
    rule {
      host = "${var.env}.trainticket.example"
    }
    tls {
      hosts       = ["api.trainticket.example", "secure.trainticket.example"]
      secret_name = "trainticket-tls"
    }
  }
}

resource "kubernetes_ingress" "legacy" {
  spec {
    rule {
      host = "legacy.trainticket.example"
    }
  }
}

resource "kubernetes_manifest" "web_ingress" {
  manifest = {
    apiVersion = "networking.k8s.io/v1"
    kind       = "Ingress"
    metadata   = { name = "web" }
    spec = {
      rules = [{ host = "web.trainticket.example", http = { paths = [{ path = "/" }] } }]
    }
  }
}

resource "kubernetes_manifest" "http_route" {
  manifest = {
    apiVersion = "gateway.networking.k8s.io/v1"
    kind       = "HTTPRoute"
    metadata   = { name = "orders" }
    spec = {
      hostnames = ["routes.trainticket.example"]
      rules     = [{ matches = [{ path = { type = "PathPrefix", value = "/orders" } }] }]
    }
  }
}

resource "kubernetes_manifest" "edge_gateway" {
  manifest = {
    apiVersion = "gateway.networking.k8s.io/v1"
    kind       = "Gateway"
    metadata   = { name = "edge" }
    spec = {
      listeners = [
        { name = "https", hostname = "gw.trainticket.example", port = 443, protocol = "HTTPS" },
        { name = "http", port = 80, protocol = "HTTP" },
      ]
    }
  }
}

resource "kubernetes_manifest" "mesh_virtual_service" {
  manifest = {
    apiVersion = "networking.istio.io/v1alpha3"
    kind       = "VirtualService"
    metadata   = { name = "mesh" }
    spec = {
      hosts = ["mesh.trainticket.example", "*", kubernetes_service.mesh.metadata[0].name]
    }
  }
}

# A DestinationRule's `host` names the Service it shapes traffic to - not a hostname
# the infra space owns.
resource "kubernetes_manifest" "mesh_destination_rule" {
  manifest = {
    apiVersion = "networking.istio.io/v1alpha3"
    kind       = "DestinationRule"
    metadata   = { name = "mesh" }
    spec       = { host = "mesh-backend" }
  }
}

resource "aws_lb_listener_rule" "orders" {
  listener_arn = "arn:aws:elasticloadbalancing:eu-west-1:000000000000:listener/app/x/y/z"
  condition {
    host_header {
      values = ["lb.trainticket.example", "lb2.trainticket.example"]
    }
  }
  condition {
    path_pattern {
      values = ["/api/*"]
    }
  }
  action {
    type             = "forward"
    target_group_arn = "arn:aws:elasticloadbalancing:eu-west-1:000000000000:targetgroup/orders/1"
  }
}

resource "aws_route53_record" "www" {
  zone_id = "Z000000000000"
  name    = "www.trainticket.example"
  type    = "A"
  alias {
    name                   = "dualstack.lb.eu-west-1.elb.amazonaws.com"
    zone_id                = "Z111111111111"
    evaluate_target_health = true
  }
}

# A fully qualified name may end in the root's dot; a caller's URL never does.
resource "aws_route53_record" "cdn" {
  zone_id = "Z000000000000"
  name    = "cdn.trainticket.example."
  type    = "CNAME"
  records = ["d111111abcdef8.cloudfront.net"]
}

# A bare label is relative to its zone: the FQDN is not in this block, and a bare
# label is exactly the shape a service name has.
resource "aws_route53_record" "relative" {
  zone_id = "Z000000000000"
  name    = "orders"
  type    = "A"
  records = ["10.0.0.1"]
}

resource "aws_route53_record" "verify" {
  zone_id = "Z000000000000"
  name    = "_verify.trainticket.example"
  type    = "TXT"
  records = ["token"]
}

# An ACM / DKIM validation record: an underscore label is never an HTTP host.
resource "aws_route53_record" "acm_validation" {
  zone_id = "Z000000000000"
  name    = "_3f2a1b.www.trainticket.example"
  type    = "CNAME"
  records = ["_9c8d7e.acm-validations.aws."]
}

resource "aws_cloudfront_distribution" "static" {
  aliases             = ["static.trainticket.example", "assets.trainticket.example"]
  default_root_object = "index.html"
  origin {
    domain_name = "static-bucket.s3.amazonaws.com"
    origin_id   = "s3"
  }
  viewer_certificate {
    acm_certificate_arn      = aws_acm_certificate.static.arn
    minimum_protocol_version = "TLSv1.2_2021"
    ssl_support_method       = "sni-only"
  }
  logging_config {
    bucket          = "static-logs.s3.amazonaws.com"
    include_cookies = false
  }
}

resource "aws_api_gateway_rest_api" "legacy" {
  name = "legacy-rest-api"
}

# A stage is a path segment under the API's host, not a hostname.
resource "aws_api_gateway_stage" "prod" {
  rest_api_id          = aws_api_gateway_rest_api.legacy.id
  stage_name           = "prod"
  xray_tracing_enabled = true
  access_log_settings {
    destination_arn = aws_cloudwatch_log_group.legacy_access.arn
    format          = "$context.requestId"
  }
}

resource "aws_api_gateway_domain_name" "legacy" {
  domain_name = "rest.trainticket.example"
}

resource "azurerm_application_gateway" "portal" {
  name = "portal-agw"
  http_listener {
    name      = "portal"
    host_name = "portal.trainticket.example"
  }
  http_listener {
    name      = "portal-admin"
    host_name = "portal-admin.trainticket.example"
  }
}

resource "aws_acm_certificate" "static" {
  domain_name       = "static.trainticket.example"
  validation_method = "DNS"
  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_cloudwatch_log_group" "legacy_access" {
  name              = "legacy-rest-api-access"
  retention_in_days = 365
  kms_key_id        = "alias/logs-cmk"
}
