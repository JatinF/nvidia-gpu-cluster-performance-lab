variable "project_id" { type = string }
variable "region" {
  type    = string
  default = "us-central1"
}
variable "zone" {
  type    = string
  default = "us-central1-a"
}
variable "cluster_name" { type = string }
variable "node_count" {
  type    = number
  default = 1
}
variable "machine_type" {
  type    = string
  default = "g2-standard-24"   # 2x L4: a low-cost Tier 3 (multi-GPU) validation target
}
variable "accelerator_type" {
  type    = string
  default = "nvidia-l4"
}
variable "gpus_per_node" {
  type    = number
  default = 2
}
