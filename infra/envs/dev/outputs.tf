output "wif_provider" {
  description = "workload_identity_provider for google-github-actions/auth."
  value       = module.wif_github.provider
}

output "ci_service_account" {
  value = module.iam.emails["ci"]
}

output "artifact_registry" {
  value = module.artifact_registry.repository_url
}

output "buckets" {
  value = module.storage.names
}

output "bigquery_table" {
  value = module.bigquery.table
}

output "gke_cluster" {
  value = var.enable_gke ? module.gke_autopilot[0].name : null
}

output "cloud_run_url" {
  value = var.enable_cloud_run_gpu ? module.cloud_run_gpu[0].url : null
}
