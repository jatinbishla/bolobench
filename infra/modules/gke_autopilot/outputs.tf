output "name" { value = google_container_cluster.this.name }
output "endpoint" {
  value     = google_container_cluster.this.endpoint
  sensitive = true
}
