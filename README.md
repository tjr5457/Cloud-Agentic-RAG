# Industry-Style Agentic RAG (Full-Stack)

Production-ready full-stack application converted from [Agentic_RAG.ipynb](Agentic_RAG.ipynb), featuring a modular **FastAPI + LangGraph** backend and a **React + TypeScript + Vite** frontend with real-time node execution tracing and knowledge base ingestion.

## Project Structure

```text
rag/
├── .env                          # Local API keys (GROQ, TAVILY, PINECONE)
├── .env.example                  # Environment variable template
├── .gitignore
├── docker-compose.yml            # Multi-container orchestration
├── Agentic_RAG.ipynb             # Original reference notebook
│
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py               # FastAPI app factory, lifespan, CORS, error handlers
│   │   ├── core/
│   │   │   ├── config.py         # Pydantic settings loaded from root .env
│   │   │   ├── logging.py        # Structured logging configuration
│   │   │   └── exceptions.py     # Domain exceptions & HTTP error mappers
│   │   ├── schemas/
│   │   │   ├── chat.py           # Request/response/trace/citation/SSE schemas
│   │   │   ├── ingest.py         # URL/text ingestion & KB stats schemas
│   │   │   └── health.py         # Health & graph topology schemas
│   │   ├── services/
│   │   │   ├── llm.py            # Groq LLM factory
│   │   │   ├── embeddings.py     # HuggingFace sentence-transformers embeddings
│   │   │   ├── vectorstore.py    # Pinecone index management & retrieval
│   │   │   ├── web_search.py     # Tavily search client & result formatting
│   │   │   └── ingestion.py      # Document loading, chunking & Pinecone upsert
│   │   ├── agent/
│   │   │   ├── state.py          # AgentState & structured Pydantic grader outputs
│   │   │   ├── prompts.py        # Centralized prompt templates
│   │   │   ├── nodes.py          # LangGraph nodes & conditional edge routers
│   │   │   └── graph.py          # Compiled StateGraph + sync/stream runners
│   │   └── api/
│   │       ├── deps.py           # FastAPI dependency injection
│   │       └── v1/
│   │           ├── router.py     # API v1 router
│   │           ├── health.py     # GET /api/v1/health, GET /api/v1/graph
│   │           ├── chat.py       # POST /api/v1/chat, POST /api/v1/chat/stream
│   │           └── ingest.py     # POST /api/v1/ingest/url, /ingest/text, GET /kb/stats
│   └── tests/
│       ├── conftest.py
│       ├── test_graph.py         # Unit tests for all LangGraph routes & retries
│       └── test_api.py           # FastAPI endpoint & SSE streaming tests
│
└── frontend/
    ├── Dockerfile
    ├── nginx.conf
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── index.css
        ├── types/rag.ts          # TypeScript interfaces aligned with backend schemas
        ├── api/client.ts         # Typed HTTP + SSE streaming API client
        ├── hooks/useAgentChat.ts # Chat & live graph trace state hook
        └── components/
            ├── Header.tsx
            ├── ChatPanel.tsx
            ├── ExecutionTrace.tsx
            ├── KnowledgeBasePanel.tsx
            └── SamplePrompts.tsx
```

## LangGraph Agentic Workflow

1. **Route Question (`route_question`)**: Classifies whether the query needs the private KB (`kb`) or can be answered directly (`direct`).
2. **Retrieve Private KB (`retrieve_kb`)**: Queries Pinecone (`all-MiniLM-L6-v2`, 384 dims) for top-k chunks.
3. **Grade KB Evidence (`grade_kb_evidence`)**: Grades retrieved context as `good` or `weak`.
4. **Web Search Fallback (`search_web`)**: Invokes Tavily only when private KB evidence is `weak`.
5. **Grade Web Evidence (`grade_web_evidence`)**: Grades web evidence; if `weak` and `retry_count < MAX_RETRIES`, routes to `rewrite_query` and retries from `retrieve_kb`; otherwise returns `answer_insufficient`.
6. **Grounded Generation**: Generates from `private_kb`, `web_search`, `direct`, or `insufficient_evidence` with source tracking and citations.

## CI/CD and AWS deployment

The GitHub Actions workflow runs a required test job before building or deploying anything:

- Backend: `python -m pytest tests -q`
- Frontend: `npm ci`, `npm run typecheck`, and `npm run build`

Only after those checks pass does it build and publish both Docker images to Docker Hub and deploy the commit-tagged images to K3s when code is pushed to `main`. The frontend Docker image also installs dependencies with `npm ci` from the committed `package-lock.json`.

Create public Docker Hub repositories named `my-app-frontend` and `my-app-backend`, then add these repository Actions secrets under **Settings → Secrets and variables → Actions**:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN` (a Docker Hub access token with read/write access)
- `EC2_HOST` (the EC2 public IP from `terraform output -raw public_ip`)
- `EC2_SSH_KEY` (the private key matching the EC2 key pair)

For production, also configure `EC2_KNOWN_HOSTS` with the EC2 SSH host key obtained through a trusted channel (you can collect it with `ssh-keyscan -H <EC2_PUBLIC_IP>` and independently verify its fingerprint). Without it, the workflow uses `ssh-keyscan` on the runner.

Launch the EC2 host from PowerShell (use an existing EC2 key pair in `ap-southeast-2`):

```powershell
Set-Location terraform
terraform init
terraform plan -var="key_name=YOUR_KEY_PAIR"
terraform apply -var="key_name=YOUR_KEY_PAIR"
terraform output -raw public_ip
```

Port 22 is open to the internet by default so GitHub-hosted runners can connect; use a self-hosted runner or restrict `ssh_allowed_cidr` for tighter production access. The security group exposes only SSH and HTTP port `80`. Both Kubernetes services are `ClusterIP`; public NodePorts `30080` and `30081` are not used. Traefik routes HTTP port `80` to `frontend-svc`, and the frontend Nginx proxies `/api/` to `backend-svc`.

After pushing to `main`, browse to `http://<EC2_PUBLIC_IP>`. Backend health is available through the ingress at `http://<EC2_PUBLIC_IP>/api/v1/health`, and the Kubernetes readiness endpoint is `http://<EC2_PUBLIC_IP>/api/v1/health/ready`. The readiness endpoint returns `503` when required API keys are missing and is used by the backend readiness probe. The embedding model is warmed during startup; startup fails if warm-up fails, and the first start may download the model unless it is cached.

## Required Kubernetes secret

The backend manifest references `rag-api-keys` as a required secret; pods will not start if it is missing. Create or update it on the EC2 host before the first rollout. Do not store secrets in Terraform state or GitHub Actions logs.

```bash
sudo k3s kubectl create secret generic rag-api-keys \
  --from-literal=GROQ_API_KEY='...' \
  --from-literal=TAVILY_API_KEY='...' \
  --from-literal=PINECONE_API_KEY='...' \
  --from-literal=AUTH_PROXY_SECRET='...'
sudo k3s kubectl rollout restart deployment/backend
```

The same secret can be updated in place with `kubectl create secret ... --dry-run=client -o yaml | kubectl apply -f -`.

### Local login accounts (`rag-users`)

The backend also mounts a required `rag-users` secret containing `users.json` with salted scrypt password hashes (no plaintext passwords). If it is missing, the backend pod will not start. Generate the secret manifest on your machine from the `backend` directory; passwords are prompted with hidden input, and each account's role comes from this file rather than the login form:

```powershell
cd backend
..\.venv\Scripts\python.exe -m scripts.manage_users create-secret `
  --user admin:admin --user manager:manager --user employee:employee `
  --output rag-users.yaml
```

Copy `rag-users.yaml` to EC2, apply it, and restart the backend:

```bash
sudo k3s kubectl apply -f - < rag-users.yaml
sudo k3s kubectl rollout restart deployment/backend
```

Restrict an account to specific namespaces with `--user alice:manager:ns-a,ns-b`. To rotate passwords, rerun `create-secret` and reapply the secret, then restart the backend. Use `python -m scripts.manage_users hash-password` to produce a single hash manually.

## Production authentication and RBAC

Local development uses the demo role selector and `X-User-*` headers. Production frontend builds hide that selector and do not send role headers. Instead the app shows a login screen when `/api/v1/auth/me` is not authenticated, and the header shows the signed-in user with a **Sign out** button.

Production supports two server-enforced authentication paths:

1. **Built-in username/password login (default).** `POST /api/v1/auth/login` verifies the credentials against the `rag-users` secret and sets a signed, expiring, `HttpOnly`, `SameSite=Lax` cookie (`rag_session`). The cookie carries only the username and expiry; the user's role and namespaces are loaded from the server-side users file on every request, so clients cannot choose or spoof their role. Sessions are signed with a key derived from `AUTH_SESSION_SECRET` when set, falling back to `AUTH_PROXY_SECRET`. Set `SESSION_COOKIE_SECURE=true` once HTTPS is enabled. `POST /api/v1/auth/logout` clears the cookie.
2. **Trusted authentication proxy (optional SSO).** In production, requests carrying `X-Auth-Proxy-Secret` matching `AUTH_PROXY_SECRET` are treated as coming from a trusted proxy and their identity headers are authoritative (taking priority over a login cookie). For this path, the proxy must:

   1. Authenticate the user.
   2. Strip every client-supplied `X-User-Id`, `X-User-Role`, `X-User-Namespaces`, and `X-Auth-Proxy-Secret` header.
   3. Inject the verified `X-User-Id`, `X-User-Role` (`employee`, `manager`, or `admin`), and optional `X-User-Namespaces` headers.
   4. Inject `X-Auth-Proxy-Secret` matching the backend's `AUTH_PROXY_SECRET`.

Requests with neither a valid session cookie nor a proxy credential fail closed (invalid/expired cookies return `401`; missing proxy credentials return `403`, or `503` if `AUTH_PROXY_SECRET` is unconfigured). The bundled Traefik ingress and frontend Nginx proxy only route traffic; use the built-in login or place an identity-aware proxy in front with the header contract above. Keep the backend `ClusterIP` service internal and do not expose it through a public NodePort.

> **Production note:** passwords and session cookies are sent in clear text over plain HTTP. Add a domain and TLS (open port `443` in Terraform or terminate TLS at an external proxy) before using real credentials, and set `SESSION_COOKIE_SECURE=true`.

Role access is hierarchical (`employee` < `manager` < `admin`). Employees retrieve only explicitly `employee`-classified chunks; managers retrieve `employee` and `manager`; admins retrieve all classifications. Only managers and admins may ingest documents or view KB stats, and non-admin namespaces are restricted by the configured/default namespace unless the user record or trusted proxy explicitly scopes them.

## Existing Pinecone vectors

Chunks with missing or invalid `access_level` metadata are treated as admin-only, and non-admin Pinecone filters exclude them. Audit existing vectors before exposing an existing knowledge base to employees or managers:

```powershell
cd backend
..\.venv\Scripts\python.exe -m scripts.reclassify_legacy_vectors
```

The script is read-only by default. To reclassify only missing/invalid vectors, apply an explicit level after verifying the content:

```powershell
..\.venv\Scripts\python.exe -m scripts.reclassify_legacy_vectors --apply --level employee
```

Use `--namespace <name>` to limit the audit or update to specific namespaces. Re-ingesting documents with the intended `access_level` is also supported.

## Ingestion and web-fallback protections

- Supported uploads: `.doc`, `.docx`, `.txt`, `.md`, and `.pdf`.
- Uploads are limited to 10 MB, extracted text to 1,000,000 characters, PDFs to 500 pages, and DOCX archives to 2,000 entries, 50 MB total uncompressed size, and 20 MB `word/document.xml`.
- Blocking upload extraction, embedding, and Pinecone upserts run in a worker thread rather than on the API event loop.
- URL ingestion allows HTTPS public web pages only. It rejects credentials, IP literals, localhost/non-public addresses, non-443 ports, unsafe redirects, non-HTML/text content types, and downloads over 5 MB.
- Web fallback accepts only trust-filtered, corroborated evidence and does not pass Tavily's aggregated answer directly to graders or generation.

To tear down the AWS resources, disable the workflow and run `terraform destroy -var="key_name=YOUR_KEY_PAIR"` from the `terraform` directory. Docker Hub images are separate and must be deleted there if no longer needed.

## Running Locally

### 1. Backend

```powershell
cd backend
uv venv .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

API docs available at `http://localhost:8000/docs`.

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 3. Running Tests

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -v
```

Frontend checks match the CI gate:

```powershell
cd frontend
npm ci
npm run typecheck
npm run build
```
