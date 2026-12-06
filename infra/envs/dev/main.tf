data "google_project" "this" {
  project_id = var.project_id
}

module "project_services" {
  source     = "../../modules/project_services"
  project_id = var.project_id
}

module "network" {
  source     = "../../modules/network"
  project_id = var.project_id
  region     = var.region
  depends_on = [module.project_services]
}

module "iam" {
  source     = "../../modules/iam"
  project_id = var.project_id
  depends_on = [module.project_services]
}

module "wif_github" {
  source                = "../../modules/wif_github"
  project_id            = var.project_id
  github_repository     = var.github_repository
  ci_service_account_id = module.iam.ids["ci"]
}

module "artifact_registry" {
  source        = "../../modules/artifact_registry"
  project_id    = var.project_id
  region        = var.region
  repository_id = var.artifact_repo
  reader_members = [
    "serviceAccount:${module.iam.emails["serve"]}",
    "serviceAccount:${module.iam.emails["trainer"]}",
  ]
  depends_on = [module.project_services]
}

module "secrets" {
  source     = "../../modules/secrets"
  project_id = var.project_id
  accessor_members = [
    "serviceAccount:${module.iam.emails["trainer"]}",
    "serviceAccount:${module.iam.emails["bench"]}",
  ]
  depends_on = [module.project_services]
}

module "storage" {
  source        = "../../modules/storage"
  project_id    = var.project_id
  location      = var.region
  force_destroy = !var.deletion_protection
  buckets = {
    data = {
      name       = var.bucket_names.data
      versioning = true
      grants = [
        { role = "roles/storage.objectAdmin", member = "serviceAccount:${module.iam.emails["trainer"]}" },
        { role = "roles/storage.objectViewer", member = "serviceAccount:${module.iam.emails["bench"]}" },
        { role = "roles/storage.objectAdmin", member = "serviceAccount:${module.iam.emails["ci"]}" },
      ]
    }
    models = {
      name       = var.bucket_names.models
      versioning = true
      grants = [
        { role = "roles/storage.objectAdmin", member = "serviceAccount:${module.iam.emails["trainer"]}" },
        { role = "roles/storage.objectViewer", member = "serviceAccount:${module.iam.emails["serve"]}" },
        { role = "roles/storage.objectViewer", member = "serviceAccount:${module.iam.emails["bench"]}" },
      ]
    }
    results = {
      name              = var.bucket_names.results
      delete_after_days = 365
      grants = [
        { role = "roles/storage.objectAdmin", member = "serviceAccount:${module.iam.emails["bench"]}" },
        { role = "roles/storage.objectViewer", member = "serviceAccount:${module.iam.emails["ci"]}" },
      ]
    }
  }
  depends_on = [module.project_services]
}

module "bigquery" {
  source              = "../../modules/bigquery"
  project_id          = var.project_id
  location            = var.region
  dataset_id          = var.bigquery_dataset
  table_id            = var.bigquery_table
  deletion_protection = var.deletion_protection
  data_editor_members = [
    "serviceAccount:${module.iam.emails["bench"]}",
    "serviceAccount:${module.iam.emails["ci"]}",
  ]
  depends_on = [module.project_services]
}

module "gke_autopilot" {
  count                    = var.enable_gke ? 1 : 0
  source                   = "../../modules/gke_autopilot"
  project_id               = var.project_id
  region                   = var.region
  network                  = module.network.network
  subnetwork               = module.network.subnetwork
  pods_range_name          = module.network.pods_range_name
  services_range_name      = module.network.services_range_name
  serve_service_account_id = module.iam.ids["serve"]
  authorized_cidrs         = var.authorized_cidrs
  deletion_protection      = var.deletion_protection
}

module "cloud_run_gpu" {
  count                 = var.enable_cloud_run_gpu ? 1 : 0
  source                = "../../modules/cloud_run_gpu"
  project_id            = var.project_id
  region                = var.gpu_region
  image                 = var.serve_image != "" ? var.serve_image : "${module.artifact_registry.repository_url}/serve:latest"
  service_account_email = module.iam.emails["serve"]
  model_path            = var.model_path
  invoker_members       = ["serviceAccount:${module.iam.emails["ci"]}", "serviceAccount:${module.iam.emails["bench"]}"]
  deletion_protection   = var.deletion_protection
}

module "monitoring" {
  source      = "../../modules/monitoring"
  project_id  = var.project_id
  alert_email = var.alert_email
  enable_slos = var.enable_slos
  depends_on  = [module.project_services]
}

module "budget" {
  count           = var.billing_account != "" ? 1 : 0
  source          = "../../modules/budget"
  billing_account = var.billing_account
  project_id      = var.project_id
  project_number  = data.google_project.this.number
  amount          = var.budget_amount
  currency_code   = var.budget_currency
  depends_on      = [module.project_services]
}
