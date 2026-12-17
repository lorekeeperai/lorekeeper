variable "db_password" {
  type      = string
  sensitive = true
}

variable "db_user" {
  type    = string
  default = "app"
}

variable "independent_db" {
  type    = bool
  default = true
}

variable "tracing" {
  type    = string
  default = "off"
}

variable "extra_env" {
  type    = map(string)
  default = {}
}

variable "log_level" {
  type    = string
  default = "info"
}

variable "lambda_role" {
  type = string
}
