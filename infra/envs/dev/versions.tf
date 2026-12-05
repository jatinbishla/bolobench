terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "~> 6.0"
    }
  }

  # Local state for the first run. Move to a GCS backend once the state bucket exists:
  # backend "gcs" { bucket = "<project>-tfstate" prefix = "bolobench/dev" }
}
