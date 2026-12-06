# SLOs and alerts on the serve API's Prometheus metrics (collected by Managed Service for Prometheus on GKE).
resource "google_monitoring_notification_channel" "email" {
  count        = var.alert_email == "" ? 0 : 1
  project      = var.project_id
  display_name = "BoloBench alerts"
  type         = "email"
  labels       = { email_address = var.alert_email }
}

resource "google_monitoring_custom_service" "serve" {
  project      = var.project_id
  service_id   = "bolobench-serve"
  display_name = "BoloBench serve API"
}

resource "google_monitoring_slo" "availability" {
  count               = var.enable_slos ? 1 : 0
  project             = var.project_id
  service             = google_monitoring_custom_service.serve.service_id
  slo_id              = "availability"
  display_name        = "Availability ${var.availability_target * 100}%"
  goal                = var.availability_target
  rolling_period_days = 28

  request_based_sli {
    good_total_ratio {
      good_service_filter = "metric.type=\"prometheus.googleapis.com/bolobench_requests_total/counter\" resource.type=\"prometheus_target\""
      bad_service_filter  = "metric.type=\"prometheus.googleapis.com/bolobench_errors_total/counter\" resource.type=\"prometheus_target\""
    }
  }
}

resource "google_monitoring_slo" "latency" {
  count               = var.enable_slos ? 1 : 0
  project             = var.project_id
  service             = google_monitoring_custom_service.serve.service_id
  slo_id              = "latency-p95"
  display_name        = "95% of requests under ${var.latency_p95_ms} ms"
  goal                = 0.95
  rolling_period_days = 28

  request_based_sli {
    distribution_cut {
      distribution_filter = "metric.type=\"prometheus.googleapis.com/bolobench_request_latency_seconds/histogram\" resource.type=\"prometheus_target\""
      range {
        max = var.latency_p95_ms / 1000
      }
    }
  }
}

# Fast-burn alert: budget consumed 14.4x faster than allowed (matches serve/canary.py fast_burn_threshold).
resource "google_monitoring_alert_policy" "fast_burn" {
  count        = var.enable_slos ? 1 : 0
  project      = var.project_id
  display_name = "BoloBench availability fast burn"
  combiner     = "OR"

  conditions {
    display_name = "Error budget burn rate above threshold"
    condition_threshold {
      filter          = "select_slo_burn_rate(\"${google_monitoring_slo.availability[0].name}\", \"3600s\")"
      comparison      = "COMPARISON_GT"
      threshold_value = var.fast_burn_threshold
      duration        = "0s"
    }
  }

  notification_channels = [for c in google_monitoring_notification_channel.email : c.id]
}

resource "google_monitoring_dashboard" "serve" {
  project = var.project_id
  dashboard_json = jsonencode({
    displayName = "BoloBench serve"
    mosaicLayout = {
      columns = 12
      tiles = [
        {
          width = 6, height = 4
          widget = {
            title = "Requests per second"
            xyChart = { dataSets = [{
              timeSeriesQuery = { prometheusQuery = "sum(rate(bolobench_requests_total[1m]))" }
              plotType        = "LINE"
            }] }
          }
        },
        {
          xPos = 6, width = 6, height = 4
          widget = {
            title = "p95 latency (s)"
            xyChart = { dataSets = [{
              timeSeriesQuery = { prometheusQuery = "histogram_quantile(0.95, sum by (le) (rate(bolobench_request_latency_seconds_bucket[5m])))" }
              plotType        = "LINE"
            }] }
          }
        },
        {
          yPos = 4, width = 6, height = 4
          widget = {
            title = "In-flight requests (HPA signal)"
            xyChart = { dataSets = [{
              timeSeriesQuery = { prometheusQuery = "sum(bolobench_inflight_requests)" }
              plotType        = "LINE"
            }] }
          }
        },
        {
          xPos = 6, yPos = 4, width = 6, height = 4
          widget = {
            title = "Error ratio"
            xyChart = { dataSets = [{
              timeSeriesQuery = { prometheusQuery = "sum(rate(bolobench_errors_total[5m])) / clamp_min(sum(rate(bolobench_requests_total[5m])), 1)" }
              plotType        = "LINE"
            }] }
          }
        },
      ]
    }
  })
}
