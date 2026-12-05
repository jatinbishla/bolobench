variable "project_id" { type = string }

variable "secret_ids" {
  type    = list(string)
  default = ["hf-token"]
}

variable "accessor_members" {
  type    = list(string)
  default = []
}
