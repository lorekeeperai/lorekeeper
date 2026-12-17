# Reaches through a module call whose source is another repository: the output
# it reads is evidence on the USES_MODULE edge, never a node of this space.
resource "aws_ssm_parameter" "shared_vpc_id" {
  name  = "/prod/shared-vpc-id"
  type  = "String"
  value = module.shared_vpc.vpc_id
}
