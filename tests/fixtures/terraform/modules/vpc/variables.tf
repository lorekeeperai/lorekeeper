# Declared apart from main.tf on purpose: a reference in one file resolves into a
# sibling file because the module directory, not the file, is the namespace.
variable "env" {
  type        = string
  description = "Deployment environment"
}

variable "cidr" {
  type = string
}

variable "tags" {
  type    = map(string)
  default = {}
}

variable "disks" {
  type    = list(object({ name = string }))
  default = []
}
