# One service account per job, each with only the roles it needs.
locals {
  accounts = {
    serve = {
      description = "Serving workloads (GKE / Cloud Run): read models, write metrics and logs"
      roles = [
        "roles/monitoring.metricWriter",
        "roles/logging.logWriter",
      ]
    }
    trainer = {
      description = "Training / pipeline jobs: Vertex AI, read data, write models"
      roles = [
        "roles/aiplatform.user",
        "roles/logging.logWriter",
      ]
    }
    bench = {
      description = "Benchmark runners: call Speech-to-Text and Vertex AI, write results"
      roles = [
        "roles/speech.client",
        "roles/aiplatform.user",
        "roles/bigquery.jobUser",
        "roles/logging.logWriter",
      ]
    }
    ci = {
      description = "GitHub Actions (via workload identity federation): build, push, deploy, bench"
      roles = [
        "roles/artifactregistry.writer",
        "roles/container.developer",
        "roles/aiplatform.user",
        "roles/bigquery.jobUser",
        "roles/speech.client",
      ]
    }
  }

  role_bindings = merge([
    for sa, cfg in local.accounts : {
      for r in cfg.roles : "${sa}-${r}" => { sa = sa, role = r }
    }
  ]...)
}

resource "google_service_account" "this" {
  for_each     = local.accounts
  project      = var.project_id
  account_id   = "${var.name}-${each.key}"
  display_name = "${var.name} ${each.key}"
  description  = each.value.description
}

resource "google_project_iam_member" "this" {
  for_each = local.role_bindings
  project  = var.project_id
  role     = each.value.role
  member   = "serviceAccount:${google_service_account.this[each.value.sa].email}"
}

# Bucket-scoped access is granted in the root module (least privilege: no project-wide storage roles).
