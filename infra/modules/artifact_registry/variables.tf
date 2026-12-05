variable "project_id" { type = string }
variable "region" { type = string }

variable "repository_id" {
  type    = string
  default = "bolobench"
}

variable "reader_members" {
  type        = list(string)
  description = "IAM members (serviceAccount:...) allowed to pull images."
  default     = []
}
