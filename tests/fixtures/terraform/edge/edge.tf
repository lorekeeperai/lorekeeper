resource "aws_instance" "a" {
  provider = aws.west
  for_each = { for k, v in var.map : k => v if v.enabled }
  ami      = var.x != "" ? var.x : try(data.aws_ami.d[0].id, null)
  ids      = aws_subnet.private[*].id
  names    = [for s in aws_subnet.private : s.tags["Name"]]
  lifecycle {
    ignore_changes = [tags]
    precondition {
      condition     = length(var.azs) > 0
      error_message = "need azs"
    }
  }
  metadata_options {
    http_tokens = "required"
  }
}
import { to = aws_instance.a["x"]  id = "i-123" }
removed { from = aws_instance.old  lifecycle { destroy = false } }
check "health" { data "http" "h" { url = "https://x" } assert { condition = data.http.h.status_code == 200  error_message = "down" } }
ephemeral "random_password" "p" { length = 16 }
terraform { cloud { organization = "acme" } encryption { key_provider "pbkdf2" "k" { passphrase = var.p } } }
provider "aws" { alias = "west"  for_each = var.regions  region = each.key }
