# The shared VPC module, published from its own repository and consumed by
# `envs/prod` in the infra fixture through a git:: source pinned to v1.4.0.
variable "cidr" {
  type = string
}

resource "aws_vpc" "this" {
  cidr_block = var.cidr
}
