output "emails" {
  value = { for k, v in google_service_account.this : k => v.email }
}

output "ids" {
  value = { for k, v in google_service_account.this : k => v.name }
}
