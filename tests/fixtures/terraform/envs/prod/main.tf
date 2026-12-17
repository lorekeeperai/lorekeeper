module "vpc" {
  source = "../../modules/vpc"
  region = "eu-west-1"
  cidr   = "10.0.0.0/16"
  azs    = ["eu-west-1a", "eu-west-1b"]
}

module "shared_vpc" {
  source  = "git::https://github.com/acme/terraform-modules.git//vpc?ref=v1.4.0"
  version = "1.4.0"
}

module "registry_vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "5.1.0"
}

resource "aws_route53_record" "payments" {
  zone_id = data.terraform_remote_state.dns.outputs.zone_id
  name    = "payments.acme.internal"
  records = [module.vpc.vpc_id]
}

data "terraform_remote_state" "dns" {
  backend = "s3"
  config = { bucket = "acme-tfstate", key = "dns/terraform.tfstate" }
}
