output "availability_slo" { value = one(google_monitoring_slo.availability[*].name) }
