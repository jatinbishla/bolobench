variable "project_id" { type = string }
variable "location" { type = string }

variable "force_destroy" {
  type    = bool
  default = false
}

variable "buckets" {
  description = "Map of logical key => bucket settings."
  type = map(object({
    name              = string
    versioning        = optional(bool, false)
    delete_after_days = optional(number, 0)
    grants = optional(list(object({
      role   = string
      member = string
    })), [])
  }))
}
