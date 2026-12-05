# Cloud Run service with an NVIDIA L4, scaling to zero. Requires a region that offers L4 and GPU quota.
# GPU services need instance-based billing (cpu_idle = false) and at least 4 vCPU / 16 GiB.
resource "google_cloud_run_v2_service" "this" {
  provider            = google-beta
  project             = var.project_id
  name                = var.name
  location            = var.region
  deletion_protection = var.deletion_protection
  launch_stage        = "GA"
  ingress             = "INGRESS_TRAFFIC_ALL"

  template {
    service_account                  = var.service_account_email
    max_instance_request_concurrency = var.concurrency
    timeout                          = "300s"
    gpu_zonal_redundancy_disabled    = true

    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }

    node_selector {
      accelerator = "nvidia-l4"
    }

    containers {
      image = var.image

      ports {
        container_port = 8080
      }

      env {
        name  = "MODEL_PATH"
        value = var.model_path
      }
      env {
        name  = "MODEL_ID"
        value = var.model_id
      }
      env {
        name  = "COMPUTE_TYPE"
        value = "int8_float16"
      }
      env {
        name  = "DEVICE"
        value = "cuda"
      }

      resources {
        cpu_idle = false
        limits = {
          cpu              = "8"
          memory           = "32Gi"
          "nvidia.com/gpu" = "1"
        }
      }

      startup_probe {
        http_get {
          path = "/readyz"
        }
        period_seconds    = 10
        failure_threshold = 60
        timeout_seconds   = 5
      }
    }
  }
}

# Not public: callers need roles/run.invoker.
resource "google_cloud_run_v2_service_iam_member" "invoker" {
  for_each = toset(var.invoker_members)
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.this.name
  role     = "roles/run.invoker"
  member   = each.value
}
