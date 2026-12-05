variable "project_id" { type = string }
variable "location" { type = string }

variable "dataset_id" {
  type    = string
  default = "bolobench"
}

variable "table_id" {
  type    = string
  default = "results"
}

variable "delete_contents_on_destroy" {
  type    = bool
  default = false
}

variable "deletion_protection" {
  type    = bool
  default = true
}

variable "data_editor_members" {
  type    = list(string)
  default = []
}
