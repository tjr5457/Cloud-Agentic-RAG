# AWS EC2 with K3s

Terraform creates an Ubuntu 24.04 EC2 instance in `ap-southeast-2` (default `c7i-flex.large`, selected from the Free Tier-eligible types returned for your account), configures K3s, and allows HTTP port `80` plus the configured SSH CIDR. Both application services are `ClusterIP`; no public NodePorts are exposed. Traefik routes port `80` to the frontend, whose Nginx proxy reaches the internal backend. GitHub Actions runs backend tests and frontend typecheck/build, builds and publishes the app images, then applies the manifests in `../k8s/`.

## Requirements

- Terraform 1.5 or later and AWS credentials with EC2/VPC permissions.
- A default VPC with at least one available subnet.
- An existing EC2 key pair in `ap-southeast-2`.
- Docker Hub repositories `my-app-frontend` and `my-app-backend` (public unless you configure an image pull secret).
- GitHub Actions secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `EC2_HOST`, and `EC2_SSH_KEY`.
- For host-key pinning, optionally set `EC2_KNOWN_HOSTS` to an SSH host key obtained through a trusted channel and independently verified.

## Provision

From this directory, replace the key pair value with your existing key:

```powershell
terraform init
terraform plan -var="key_name=YOUR_KEY_PAIR"
terraform apply -var="key_name=YOUR_KEY_PAIR"
terraform output -raw public_ip
```

Use the output IP as the `EC2_HOST` Actions secret. The default SSH CIDR is `0.0.0.0/0` so GitHub-hosted runners can connect; this permits SSH attempts from anywhere and should be replaced with a restricted CIDR when using a runner with static egress. The key pair is still required for authentication. The K3s kubeconfig is readable by the `ubuntu` group, not world-readable. `c7i-flex.large` has 4 GiB RAM, which provides the capacity originally intended with `t3.medium`.

Push to `main` to run the test/typecheck gate, build both Dockerfiles, and deploy the commit-tagged images. The frontend is served through the Traefik ingress at `http://<EC2_PUBLIC_IP>`. Backend health is available through the ingress at `http://<EC2_PUBLIC_IP>/api/v1/health`; the Kubernetes readiness probe uses `/api/v1/health/ready` and returns `503` when required API keys are missing.

## Required Kubernetes secret

Do not store Groq, Tavily, Pinecone, or auth proxy secrets in Terraform state or GitHub Actions logs. The `rag-api-keys` secret is required (not optional), so create it over SSH on EC2 before the first rollout:

```bash
sudo k3s kubectl create secret generic rag-api-keys \
  --from-literal=GROQ_API_KEY='...' \
  --from-literal=TAVILY_API_KEY='...' \
  --from-literal=PINECONE_API_KEY='...' \
  --from-literal=AUTH_PROXY_SECRET='...'
sudo k3s kubectl rollout restart deployment/backend
```

## Authentication proxy requirement

The backend fails closed outside development/test environments unless the request carries `X-Auth-Proxy-Secret` matching `AUTH_PROXY_SECRET`. A trusted authentication proxy must authenticate users, strip all client-supplied `X-User-*` and `X-Auth-Proxy-Secret` headers, and inject verified `X-User-Id`, `X-User-Role`, optional `X-User-Namespaces`, and `X-Auth-Proxy-Secret` headers. Traefik and the frontend Nginx proxy currently route traffic but do not provide user authentication, so configure an identity-aware proxy in front of the application/API before production use. See the root `README.md` for the full RBAC, ingestion-safety, and legacy Pinecone migration notes.

## Destroy

Disable the workflow, then from this directory run:

```powershell
terraform destroy -var="key_name=YOUR_KEY_PAIR"
```

Terraform state contains infrastructure metadata; keep it private and do not commit state files or `terraform.tfvars`. Docker Hub images are not removed by Terraform.
