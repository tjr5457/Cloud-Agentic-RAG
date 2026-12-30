output "application_url" {
  description = "Frontend NodePort URL after the GitHub Actions deployment completes."
  value       = "http://${aws_instance.app.public_ip}:30080"
}

output "backend_url" {
  description = "Backend NodePort URL."
  value       = "http://${aws_instance.app.public_ip}:30081"
}

output "instance_id" {
  description = "EC2 instance ID."
  value       = aws_instance.app.id
}

output "public_ip" {
  description = "Public IPv4 address of the K3s instance."
  value       = aws_instance.app.public_ip
}
