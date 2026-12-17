terraform {
  backend "s3" {
    bucket = "acme-tfstate"
    key    = "dns/terraform.tfstate"
    region = "eu-west-1"
  }
}

resource "aws_route53_zone" "internal" {
  name = "acme.internal"
}

output "zone_id" {
  value = aws_route53_zone.internal.zone_id
}
