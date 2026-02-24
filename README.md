# 🤖 HR Recruitment Assistant — Production LangGraph Chatbot

A production-grade AI chatbot for HR recruitment, built with **LangGraph**, **RAG**, and deployed on **AWS**.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                                  │
│    Web App / Mobile App  →  API Gateway  →  Cognito JWT Auth         │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                    ECS FARGATE API SERVER                            │
│                     FastAPI + Gunicorn                               │
│              /chat  /chat/stream  /ingest  /health                   │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                    LANGGRAPH AGENT GRAPH                             │
│                                                                      │
│  START                                                               │
│    │                                                                 │
│    ▼                                                                 │
│  [context_manager]  ◄── Token budget check + summarize if >6k tokens│
│    │                                                                 │
│    ▼                                                                 │
│  [intent_classifier]  ← Claude Haiku (fast, cheap classification)   │
│    │                                                                 │
│    ├── rag_lookup ──► [rag_retrieval] ──────────────────────┐       │
│    │                  Hybrid search + reranking              │       │
│    │                                                         │       │
│    ├── live_data ───► [tools]  ──────────────────────────────┤       │
│    │                  ATS API / Calendar / Salary data       │       │
│    │                                                         │       │
│    └── hybrid ──────► [tools] → [rag_retrieval] ────────────┤       │
│                                                              │       │
│                                                              ▼       │
│                                                    [response_generator]│
│                                                    Claude Sonnet 3.5  │
│                                                              │       │
│                                                     tool_calls?      │
│                                                      │       │       │
│                                                   yes│     no│       │
│                                                      ▼       ▼       │
│                                                   [tools]   END      │
└─────────────────────────────────────────────────────────────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────┐
│  OpenSearch      │  │  ElastiCache     │  │  DynamoDB            │
│  Serverless      │  │  Redis           │  │  hr-bot-memory       │
│  (Vector Store)  │  │  (LangGraph      │  │  (Long-term entity   │
│  1024-dim HNSW   │  │   Checkpointing) │  │   memory + TTL)      │
└──────────────────┘  └──────────────────┘  └──────────────────────┘
          ▲                                          ▲
          │                                          │
┌──────────────────┐                    ┌────────────────────────┐
│  S3 Bucket       │                    │  SageMaker Endpoint    │
│  hr-docs/        │                    │  Cross-Encoder         │
│  ├── job-desc/   │                    │  Reranker              │
│  ├── policies/   │                    │  ms-marco-MiniLM-L-6   │
│  ├── culture/    │                    └────────────────────────┘
│  └── benefits/   │
└──────────────────┘
          │
          ▼
┌──────────────────┐
│  AWS Textract    │
│  PDF Extraction  │
└──────────────────┘
```

---

## 📁 Project Structure

```
hr-recruitment-bot/
├── src/
│   ├── agents/
│   │   └── recruitment_graph.py    # LangGraph graph definition
│   ├── rag/
│   │   └── retriever.py            # Hybrid RAG pipeline + ingestion
│   ├── memory/
│   │   └── context_manager.py      # Token budget + summarization
│   ├── tools/
│   │   └── hr_tools.py             # Live API tools (ATS, calendar, salary)
│   └── api/
│       └── main.py                 # FastAPI server
├── infrastructure/
│   ├── cdk/
│   │   └── stack.py                # AWS CDK infrastructure
│   └── docker/
│       └── Dockerfile              # Multi-stage production image
├── .github/workflows/
│   └── deploy.yml                  # CI/CD pipeline
├── requirements.txt
└── README.md
```

---

## ⚡ RAG Pipeline (Production-Grade)

| Stage | Technology | Why |
|---|---|---|
| **Chunking** | Semantic (SemanticChunker) | Respects paragraph/sentence boundaries — better than fixed-size |
| **Embeddings** | Amazon Titan Embed v2 (1024-dim) | Native Bedrock, no cold starts |
| **Vector Store** | OpenSearch Serverless (HNSW) | Managed, scales to billions of vectors |
| **Sparse Search** | BM25 | Catches exact keyword matches dense misses |
| **Fusion** | RRF Ensemble (0.7 dense / 0.3 sparse) | Best of both worlds |
| **Reranking** | Cross-encoder on SageMaker | Dramatically improves top-k precision |
| **PDF Extraction** | AWS Textract | Handles scanned/complex PDFs |

---

## 🧠 Context Management

Instead of a simple sliding window, the bot uses a **3-tier memory system**:

```
Tier 1: Active Context (in-graph state)
  - Last 4 message turns
  - Retrieved RAG context (compressed)
  - Current job/candidate context
  - Budget: 6,000 tokens

Tier 2: Session Summary (Redis + graph state)
  - Progressive summarization when >6k tokens
  - Generated by Claude Haiku (fast + cheap)
  - Captures: who, what roles, key decisions

Tier 3: Long-Term Entity Memory (DynamoDB)
  - Extracted: candidate name, target role, skills, salary expectation
  - 90-day TTL
  - Loaded at session start for returning users
```

---

## 🚀 Deployment (AWS + Docker + GitHub Actions)

### Quick Start

1. **Create ECR Repository** (first time):
   ```bash
   aws ecr create-repository --repository-name hr-recruitment-bot --region us-east-1
   ```

2. **Add GitHub Secrets** (Settings → Secrets):
   - `AWS_ACCESS_KEY_ID`
   - `AWS_SECRET_ACCESS_KEY`

3. **Push to Main** to trigger automated deployment:
   ```bash
   git add .
   git commit -m "Deploy to AWS"
   git push origin main
   ```

The **GitHub Actions pipeline** will:
- Run tests on all PRs and pushes
- Build & push Docker image to ECR (on `main` only)
- Deploy to ECS Fargate (on `main` only)

### Full Deployment Guide

See **[DEPLOYMENT.md](./DEPLOYMENT.md)** for:
- Manual Docker build & push
- ECS Fargate setup (first time)
- Using AWS Secrets Manager for credentials
- Troubleshooting & rollback procedures
- Cost optimization tips

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
python main.py

# Or with Docker
docker build -f Dockerfile -t hr-bot:dev .
docker run -it -p 8080:8080 hr-bot:dev
```

---

## 🔌 API Usage

### Chat (standard)
```bash
curl -X POST https://YOUR_API_ENDPOINT/chat \
  -H "Authorization: Bearer YOUR_JWT" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What backend engineering roles are open?",
    "user_role": "candidate",
    "session_id": "optional-for-continuity"
  }'

# additional request parameters
You can also include:

- `stream`: `true` to use the streaming `/chat/stream` endpoint
- `email_notify`: `true` to trigger a confirmation email to the candidate
  after an application is handled. The provided `hr-bot-ui.html` demonstrates
  a web client that exposes this flag along with email/resume upload fields.
```

### Chat (streaming SSE)
```javascript
const es = new EventSource('/chat/stream');
es.onmessage = (e) => {
  const { content, node, done } = JSON.parse(e.data);
  if (done) return es.close();
  appendToChat(content);
};
```

---

## 💡 Key Production Decisions

| Concern | Decision | Rationale |
|---|---|---|
| **LLM** | Amazon Bedrock (Claude 3.5 Sonnet) | No cold starts, native AWS IAM auth, no API key management |
| **Checkpointing** | Redis (LangGraph native) | Sub-ms session restore, required for streaming |
| **Memory** | DynamoDB | Serverless, TTL support, cross-session persistence |
| **Reranker** | SageMaker endpoint | GPU inference, isolated from main API, auto-scaling |
| **Auth** | Cognito | Native AWS, supports SAML/OIDC for enterprise SSO |
| **Observability** | LangSmith + CloudWatch | LangSmith for LLM traces, CloudWatch for infra metrics |

---

## 📊 Estimated AWS Cost (moderate traffic)

| Service | Est. Monthly |
|---|---|
| ECS Fargate (2 tasks, 2vCPU/4GB) | ~$120 |
| OpenSearch Serverless | ~$80 |
| ElastiCache Redis (t3.medium x2) | ~$90 |
| Amazon Bedrock (Claude Sonnet) | ~$50–200 (usage) |
| SageMaker (ml.m5.xlarge) | ~$140 |
| DynamoDB + S3 + misc | ~$20 |
| **Total** | **~$500–650/mo** |

---

## 🔒 Security Checklist

- [x] Non-root Docker user
- [x] Secrets in AWS Secrets Manager (never in env vars or code)
- [x] Cognito JWT verification on every request
- [x] VPC with private subnets for all data stores
- [x] S3 bucket versioning + encryption
- [x] DynamoDB point-in-time recovery
- [x] Redis TLS in transit
- [x] IAM least-privilege task roles
- [x] CloudWatch log retention
