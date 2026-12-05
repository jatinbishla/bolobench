variable "project_id" { type = string }

variable "name" {
  type    = string
  default = "bolobench"
}

variable "github_repository" {
  type        = string
  description = "owner/repo allowed to authenticate, e.g. your-user/bolobench."
  validation {
    condition     = can(regex("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", var.github_repository))
    error_message = "github_repository must look like owner/repo."
  }
}

variable "ci_service_account_id" {
  type        = string
  description = "Fully qualified ID (projects/.../serviceAccounts/...) of the CI service account."
}
