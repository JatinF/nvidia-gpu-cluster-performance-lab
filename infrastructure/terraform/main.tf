# Optional: provisions a small GPU test pool on a managed Kubernetes service for Tier 2/3 validation.
# This module is NOT applied by CI. Instance types, quotas and prices are the operator's responsibility.
terraform {
  required_version = ">= 1.6"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 6.0" }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_container_node_pool" "gpu" {
  name     = "gpulab-gpu-pool"
  cluster  = var.cluster_name
  location = var.zone

  node_count = var.node_count

  node_config {
    machine_type = var.machine_type
    guest_accelerator {
      type  = var.accelerator_type
      count = var.gpus_per_node
      gpu_driver_installation_config { gpu_driver_version = "LATEST" }
    }
    labels = { "gpulab/pool" = "benchmark" }
    taint {
      key    = "nvidia.com/gpu"
      value  = "present"
      effect = "NO_SCHEDULE"
    }
    oauth_scopes = ["https://www.googleapis.com/auth/cloud-platform"]
  }
}
