output "table" { value = "${var.project_id}.${google_bigquery_dataset.this.dataset_id}.${google_bigquery_table.results.table_id}" }
