variable "billing_account" {
  type        = string
  description = "Billing account ID (XXXXXX-XXXXXX-XXXXXX)."
}

variable "project_id" { type = string }
variable "project_number" { type = string }

variable "amount" {
  type        = number
  default     = 50
  description = "Budget amount (PLAN.md: alert at 50)."
}

variable "currency_code" {
  type    = string
  default = "USD"
}

variable "thresholds" {
  type    = list(number)
  default = [0.5, 0.9, 1.0]
}
