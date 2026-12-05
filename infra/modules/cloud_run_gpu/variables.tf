variable "project_id" { type = string }
variable "region" { type = string }

variable "name" {
  type    = string
  default = "bolobench"
}

variable "image" { type = string }
variable "service_account_email" { type = string }
variable "model_path" { type = string }

variable "model_id" {
  type    = string
  default = "stable"
}

variable "max_instances" {
  type    = number
  default = 2
}

variable "concurrency" {
  type    = number
  default = 4
}

variable "invoker_members" {
  type    = list(string)
  default = []
}

variable "deletion_protection" {
  type    = bool
  default = true
}
