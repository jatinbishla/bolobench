resource "google_bigquery_dataset" "this" {
  project                    = var.project_id
  dataset_id                 = var.dataset_id
  location                   = var.location
  description                = "BoloBench benchmark results"
  delete_contents_on_destroy = var.delete_contents_on_destroy
}

# Schema mirrors bench/results.py BQ_SCHEMA (a test keeps the two in sync).
resource "google_bigquery_table" "results" {
  project             = var.project_id
  dataset_id          = google_bigquery_dataset.this.dataset_id
  table_id            = var.table_id
  deletion_protection = var.deletion_protection

  time_partitioning {
    type  = "DAY"
    field = "run_ts"
  }

  schema = jsonencode([
    { name = "run_ts", type = "TIMESTAMP", mode = "REQUIRED" },
    { name = "kind", type = "STRING", mode = "NULLABLE" },
    { name = "runner", type = "STRING", mode = "NULLABLE" },
    { name = "model_id", type = "STRING", mode = "NULLABLE" },
    { name = "condition", type = "STRING", mode = "NULLABLE" },
    { name = "split", type = "STRING", mode = "NULLABLE" },
    { name = "dataset", type = "STRING", mode = "NULLABLE" },
    { name = "n_utterances", type = "INTEGER", mode = "NULLABLE" },
    { name = "audio_seconds", type = "FLOAT", mode = "NULLABLE" },
    { name = "wer", type = "FLOAT", mode = "NULLABLE" },
    { name = "cer", type = "FLOAT", mode = "NULLABLE" },
    { name = "mer", type = "FLOAT", mode = "NULLABLE" },
    { name = "switch_point_error", type = "FLOAT", mode = "NULLABLE" },
    { name = "entity_error", type = "FLOAT", mode = "NULLABLE" },
    { name = "latency_p50_ms", type = "FLOAT", mode = "NULLABLE" },
    { name = "latency_p95_ms", type = "FLOAT", mode = "NULLABLE" },
    { name = "cost_usd", type = "FLOAT", mode = "NULLABLE" },
    { name = "raw_json", type = "STRING", mode = "NULLABLE" },
  ])
}

resource "google_bigquery_dataset_iam_member" "editors" {
  for_each   = toset(var.data_editor_members)
  project    = var.project_id
  dataset_id = google_bigquery_dataset.this.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = each.value
}
