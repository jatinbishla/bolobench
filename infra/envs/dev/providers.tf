provider "google" {
  project = var.project_id
  region  = var.region
  # Needed for APIs (e.g. Billing Budgets) that reject user ADC without a quota project.
  user_project_override = true
  billing_project       = var.project_id
}

provider "google-beta" {
  project               = var.project_id
  region                = var.region
  user_project_override = true
  billing_project       = var.project_id
}
