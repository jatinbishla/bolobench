variable "project_id" { type = string }

variable "alert_email" {
  type        = string
  default     = ""
  description = "Where to send alerts. Empty disables the notification channel."
}

variable "availability_target" {
  type    = number
  default = 0.995
}

variable "latency_p95_ms" {
  type    = number
  default = 3000
}

variable "fast_burn_threshold" {
  type    = number
  default = 14.4
}

variable "enable_slos" {
  type        = bool
  default     = false
  description = "Create SLOs and the burn-rate alert. They need the serve API Prometheus metrics to exist (after the first GKE deploy)."
}
