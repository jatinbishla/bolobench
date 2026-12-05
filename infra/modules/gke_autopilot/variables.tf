variable "project_id" { type = string }
variable "region" { type = string }

variable "name" {
  type    = string
  default = "bolobench"
}

variable "network" { type = string }
variable "subnetwork" { type = string }
variable "pods_range_name" { type = string }
variable "services_range_name" { type = string }
variable "serve_service_account_id" { type = string }

variable "deletion_protection" {
  type    = bool
  default = true
}

variable "authorized_cidrs" {
  description = "CIDRs allowed to reach the control plane (set to your own IP; empty list blocks everyone)."
  type        = list(object({ cidr = string, name = string }))
  default     = []
}

variable "labels" {
  type    = map(string)
  default = { project = "bolobench" }
}
