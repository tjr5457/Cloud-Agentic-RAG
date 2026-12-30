variable "aws_region" {
  description = "AWS region in which to create the EC2 instance."
  type        = string
  default     = "ap-southeast-2"
}

variable "instance_type" {
  description = "EC2 instance type; c7i-flex.large is eligible in the provided account/region list."
  type        = string
  default     = "c7i-flex.large"
}

variable "key_name" {
  description = "Name of an existing EC2 key pair in the selected region."
  type        = string
}

variable "ssh_allowed_cidr" {
  description = "IPv4 CIDR allowed to SSH to the instance. Restrict to your public IP when possible."
  type        = string
  default     = "0.0.0.0/0"
}
