variable "project_id" {
  type        = string
  description = "GCP project ID (config.yaml gcp.project)."
}

variable "region" {
  type        = string
  description = "Main region (config.yaml gcp.region)."
}

variable "gpu_region" {
  type        = string
  description = "Cloud Run GPU region (config.yaml gcp.gpu_region)."
}

variable "github_repository" {
  type        = string
  description = "owner/repo allowed to deploy through workload identity federation."
}

variable "bucket_names" {
  type = object({
    data    = string
    models  = string
    results = string
  })
  description = "Bucket names (config.yaml buckets.*)."
}

variable "bigquery_dataset" {
  type    = string
  default = "bolobench"
}

variable "bigquery_table" {
  type    = string
  default = "results"
}

variable "artifact_repo" {
  type    = string
  default = "bolobench"
}

variable "billing_account" {
  type        = string
  default     = ""
  description = "Billing account ID. Empty skips the budget module."
}

variable "budget_amount" {
  type        = number
  default     = 50
  description = "Budget in the billing account currency (roughly 50 USD)."
}

variable "budget_currency" {
  type        = string
  default     = "USD"
  description = "Must match the billing account currency (other currencies are rejected with INVALID_ARGUMENT)."
}

variable "alert_email" {
  type    = string
  default = ""
}

variable "authorized_cidrs" {
  type        = list(object({ cidr = string, name = string }))
  default     = []
  description = "CIDRs allowed to reach the GKE control plane."
}

variable "enable_gke" {
  type        = bool
  default     = false
  description = "Autopilot cluster (control-plane fee applies; GPU nodes only exist while pods request them)."
}

variable "enable_cloud_run_gpu" {
  type        = bool
  default     = false
  description = "Create the Cloud Run GPU service. Needs an image in Artifact Registry and L4 quota, so off by default."
}

variable "serve_image" {
  type        = string
  default     = ""
  description = "Image for Cloud Run. Empty uses <repo>/serve:latest."
}

variable "model_path" {
  type        = string
  default     = "/models/current"
  description = "MODEL_PATH inside the serve container."
}

variable "deletion_protection" {
  type    = bool
  default = true
}

variable "enable_slos" {
  type        = bool
  default     = false
  description = "Create SLOs and burn-rate alert. Needs serve metrics in Cloud Monitoring (after the first deploy)."
}
