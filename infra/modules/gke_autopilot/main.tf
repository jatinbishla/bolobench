# Autopilot manages nodes; GPU nodes appear only while a pod requesting nvidia-l4 exists and disappear afterwards,
# so an idle cluster has no GPU cost. Workload Identity is always on in Autopilot.
resource "google_container_cluster" "this" {
  project  = var.project_id
  name     = var.name
  location = var.region

  enable_autopilot    = true
  deletion_protection = var.deletion_protection

  network    = var.network
  subnetwork = var.subnetwork

  ip_allocation_policy {
    cluster_secondary_range_name  = var.pods_range_name
    services_secondary_range_name = var.services_range_name
  }

  private_cluster_config {
    enable_private_nodes    = true
    enable_private_endpoint = false
  }

  master_authorized_networks_config {
    dynamic "cidr_blocks" {
      for_each = var.authorized_cidrs
      content {
        cidr_block   = cidr_blocks.value.cidr
        display_name = cidr_blocks.value.name
      }
    }
  }

  release_channel {
    channel = "REGULAR"
  }

  monitoring_config {
    managed_prometheus {
      enabled = true
    }
  }

  resource_labels = var.labels
}

# Workload Identity: the Kubernetes service account used by serve/k8s (bolobench/bolobench-serve) may act as the serve GSA.
resource "google_service_account_iam_member" "workload_identity" {
  service_account_id = var.serve_service_account_id
  role               = "roles/iam.workloadIdentityUser"
  member             = "serviceAccount:${var.project_id}.svc.id.goog[bolobench/bolobench-serve]"
  depends_on         = [google_container_cluster.this]
}
