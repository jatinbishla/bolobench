resource "google_storage_bucket" "this" {
  for_each                    = var.buckets
  project                     = var.project_id
  name                        = each.value.name
  location                    = var.location
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = var.force_destroy

  versioning {
    enabled = each.value.versioning
  }

  dynamic "lifecycle_rule" {
    for_each = each.value.delete_after_days > 0 ? [1] : []
    content {
      condition {
        age = each.value.delete_after_days
      }
      action {
        type = "Delete"
      }
    }
  }
}

# Bucket-scoped IAM (not project-wide).
resource "google_storage_bucket_iam_member" "this" {
  for_each = {
    for b in flatten([
      for key, cfg in var.buckets : [
        for grant in cfg.grants : { id = "${key}-${grant.role}-${grant.member}", key = key, role = grant.role, member = grant.member }
      ]
    ]) : b.id => b
  }
  bucket = google_storage_bucket.this[each.value.key].name
  role   = each.value.role
  member = each.value.member
}
