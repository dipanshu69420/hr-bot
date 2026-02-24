# HR Recruitment Bot — Complete Functionality & Configuration Reference

---

## 👥 Who Uses It & What They Can Do

The bot serves **3 user roles**, each with its own persona, system prompt, and access controls.

---

## 🎯 CANDIDATE Functionalities

### 1. Job Discovery
- "What engineering roles are open right now?"
- "Show me remote jobs in product management"
- "Are there any entry-level data science positions?"
- **How:** Calls `search_job_descriptions` tool → pulls live data from ATS (Greenhouse/Workday)

### 2. Job Description Q&A
- "What are the responsibilities for the Senior Backend role?"
- "What tech stack does the frontend team use?"
- "Is this role fully remote or hybrid?"
- **How:** RAG retrieval from indexed JD PDFs in vector store

### 3. Application Status Tracking
- "What's the status of my application?"
- "Has my resume been reviewed yet?"
- "What stage is my Software Engineer application at?"
- **How:** Calls `check_application_status` tool with candidate email → queries ATS API

### 4. Resume & Application Guidance
- "How should I tailor my resume for this role?"
- "What keywords should I include for a PM position?"
- "Can you review my cover letter approach?"
- **How:** RAG from indexed resume guidelines + LLM synthesis

### 5. Interview Preparation
- "What kind of questions should I expect for a data engineering interview?"
- "How do I prepare for a system design round?"
- "What's the interview process like here?"
- **How:** RAG from interview prep guides + company-specific process docs

### 6. Company Culture & Benefits
- "What's the work-from-home policy?"
- "What benefits does the company offer?"
- "How is the engineering culture here?"
- **How:** RAG from culture/benefits PDFs + `fetch_company_culture` tool

### 7. Salary Expectations
- "What's the typical salary for a Senior SWE in Bangalore?"
- "Is my salary expectation of ₹30L reasonable for 5 years of experience?"
- **How:** Calls `get_salary_benchmarks` tool → market data API

### 8. Referral & Application Process
- "How do I apply for a role?"
- "Can someone refer me internally?"
- "What documents do I need to submit?"
- **How:** RAG from HR policy documents

---

## 🧑‍💼 RECRUITER Functionalities

### 9. Candidate Pipeline Management
- "Show me the pipeline for the Senior DevOps role"
- "How many candidates are in the final round for Job ID 1234?"
- "Who's stuck in the screening stage?"
- **How:** Calls `get_candidate_pipeline` tool → ATS API

### 10. Resume / Profile Screening Assistance
- "Summarize the top candidates for the ML Engineer role"
- "What should I look for when screening for a product manager?"
- "Which candidates meet the minimum requirements?"
- **How:** RAG from screening rubrics + LLM analysis

### 11. JD Creation & Optimization
- "Help me write a job description for a Staff Data Engineer"
- "Is this JD clear and inclusive?"
- "Add a section about growth opportunities to this JD"
- **How:** LLM generation grounded in existing JD templates from RAG

### 12. Interview Scheduling
- "Schedule a technical interview for candidate John Doe for Job 456"
- "Set up panel interviews with the engineering team"
- **How:** Calls `schedule_interview` tool → Calendar API integration

### 13. Compliance & Policy Q&A
- "What's the background check policy?"
- "How many interview rounds are we allowed before an offer?"
- "What's the process for diversity hiring requirements?"
- **How:** RAG from HR policy and compliance documents

### 14. Offer Letter & Onboarding Guidance
- "What's included in the standard offer package?"
- "What documents does a new hire need to submit?"
- **How:** RAG from onboarding docs

---

## 🧑‍💻 HIRING MANAGER Functionalities

### 15. Role Definition & Leveling
- "Help me define the scope for a Staff vs Principal Engineer"
- "What competencies should a senior PM have at this company?"
- **How:** RAG from leveling guides + LLM synthesis

### 16. Compensation Benchmarking
- "What's the market rate for a Principal ML Engineer in the US?"
- "Is our offer of $180K competitive for a Staff SWE?"
- **How:** Calls `get_salary_benchmarks` → market data, grounded by internal comp RAG docs

### 17. Candidate Evaluation Support
- "What rubric should I use to evaluate system design skills?"
- "How do I assess culture fit without bias?"
- **How:** RAG from interview guides + LLM

### 18. Pipeline Visibility
- "How many candidates are we interviewing for my open roles?"
- "What's the current headcount status on the backend team?"
- **How:** Calls `get_candidate_pipeline` tool

### 19. Offer Decision Support
- "Should I extend an offer at L5 or L6 for this candidate?"
- "What's the difference in total comp between L5 and L6?"
- **How:** LLM reasoning grounded in leveling + compensation RAG docs

---

## 🤖 Core Bot Capabilities (All Roles)

### 20. Multi-turn Conversation Memory
The bot remembers the entire conversation across turns using:
- Active context (last N messages in graph state)
- Progressive summarization when token limit is reached
- Entity memory (candidate name, target role, skills) persisted to DB

### 21. Intelligent Intent Routing
Every message is classified as:
- `rag_lookup` → search internal HR documents
- `live_data` → call ATS/calendar/salary APIs
- `hybrid` → both
- `general` → answered from context alone

### 22. Streaming Responses
Real-time token-by-token streaming via SSE (`/chat/stream` endpoint).

### 23. Session Continuity
Sessions persist across page refreshes and reconnects via Redis/SQLite checkpointing.

---

## ⚙️ CONFIGURATION REFERENCE

### Quick Start Config (Minimal — Get Running in 5 min)

```env
# .env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_from_aistudio.google.com
GEMINI_MODEL=gemini-2.0-flash

EMBEDDING_PROVIDER=google
VECTOR_STORE=chroma
CHROMA_PERSIST_DIR=./chroma_db

CHECKPOINTER=sqlite
MEMORY_BACKEND=sqlite
DOC_STORAGE=local
LOCAL_DOCS_PATH=./docs

ATS_PROVIDER=mock
CALENDAR_PROVIDER=mock
SALARY_PROVIDER=mock
AUTH_PROVIDER=none
```

---

### LLM Provider Options

| Provider | Cost | Speed | Quality | Setup |
|---|---|---|---|---|
| `gemini` + `gemini-2.0-flash` | **FREE** (1.5K req/day) | ⚡ Very fast | ⭐⭐⭐⭐ | Get API key at aistudio.google.com |
| `gemini` + `gemini-2.0-flash-lite` | **FREE** (higher quota) | ⚡⚡ Fastest | ⭐⭐⭐ | Same API key |
| `ollama` + `llama3.1` | **FREE** forever | 🐢 Depends on HW | ⭐⭐⭐⭐ | Install Ollama locally |
| `ollama` + `mistral` | **FREE** forever | ⚡ Fast | ⭐⭐⭐ | `ollama pull mistral` |
| `ollama` + `gemma2:9b` | **FREE** forever | Medium | ⭐⭐⭐⭐ | `ollama pull gemma2:9b` |
| `openai` + `gpt-4o-mini` | ~$0.15/1M tokens | ⚡ Fast | ⭐⭐⭐⭐ | OpenAI API key |

---

### Embedding Options

| Provider | Cost | Dimensions | Setup |
|---|---|---|---|
| `google` (text-embedding-004) | **FREE** with Gemini API key | 768 | Auto with GEMINI_API_KEY |
| `ollama` (nomic-embed-text) | **FREE** local | 768 | `ollama pull nomic-embed-text` |
| `huggingface` (BAAI/bge-small) | **FREE** local | 384 | Auto-downloads model |

---

### Vector Store Options

| Store | Cost | Best For | Persistence |
|---|---|---|---|
| `chroma` | **FREE** | Local dev, small-medium scale | File (local dir) |
| `faiss` | **FREE** | In-memory, fast prototyping | Memory only |
| `opensearch` | AWS cost | Production, AWS deployment | Cloud |
| `pinecone` | Free tier + paid | Production, managed cloud | Cloud |

---

### Session Checkpointing Options

| Backend | Cost | Best For |
|---|---|---|
| `sqlite` | **FREE** | Local dev, single-server |
| `memory` | **FREE** | Testing, no persistence |
| `redis` | ~$70/mo on AWS | Production, multi-instance |

---

### ATS Integration Options

| Provider | Setup Needed |
|---|---|
| `mock` | Nothing — uses fake data |
| `greenhouse` | `GREENHOUSE_API_KEY` from your Greenhouse account |
| `workday` | `WORKDAY_TENANT`, `WORKDAY_CLIENT_ID`, `WORKDAY_CLIENT_SECRET` |

---

### Full Config Variable Index

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | LLM backend: gemini / ollama / openai |
| `GEMINI_API_KEY` | — | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model variant |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.1` | Ollama model name |
| `EMBEDDING_PROVIDER` | `google` | Embedding backend |
| `VECTOR_STORE` | `chroma` | Vector database |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `CHECKPOINTER` | `sqlite` | Session storage backend |
| `SQLITE_DB_PATH` | `./hr_bot_checkpoints.db` | SQLite checkpoint path |
| `REDIS_URL` | `redis://localhost:6379` | Redis URL (if using redis) |
| `MEMORY_BACKEND` | `sqlite` | Long-term memory backend |
| `DOC_STORAGE` | `local` | Document storage: local / s3 |
| `LOCAL_DOCS_PATH` | `./docs` | Local documents directory |
| `ATS_PROVIDER` | `mock` | ATS integration: greenhouse / workday / mock |
| `CALENDAR_PROVIDER` | `mock` | Calendar: google / calendly / mock |
| `SALARY_PROVIDER` | `mock` | Salary data: levels_fyi / mock |
| `AUTH_PROVIDER` | `none` | Auth: none / jwt / cognito |
| `JWT_SECRET_KEY` | — | Secret for JWT signing |
| `RAG_TOP_K` | `5` | Documents to retrieve per query |
| `RAG_RERANK` | `true` | Enable cross-encoder reranking |
| `MAX_CONTEXT_TOKENS` | `6000` | Token budget before compression |
| `RATE_LIMIT_PER_MINUTE` | `30` | API rate limit per user |
| `LANGSMITH_ENABLED` | `false` | Enable LangSmith tracing |

---

## 🗂️ Documents to Put in `./docs/`

```
docs/
├── job-descriptions/       ← PDF/DOCX of all open roles
│   ├── senior-swe.pdf
│   └── product-manager.pdf
│
├── policies/               ← HR policy documents
│   ├── interview-policy.pdf
│   └── offer-process.pdf
│
├── culture/                ← Culture, values, DEI docs
│   └── company-culture.pdf
│
├── benefits/               ← Benefits, perks, compensation guides
│   └── benefits-guide.pdf
│
└── resume-guides/          ← Resume tips, screening rubrics
    └── resume-tips.pdf
```

---

## 🚀 Getting Started (3 Steps)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env — at minimum: GEMINI_API_KEY

# 3. Add your docs and start
mkdir -p docs/job-descriptions
# Drop your JD PDFs in docs/

python -m uvicorn src.api.main:app --reload --port 8080
```

Then test:
```bash
curl -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What engineering roles are open?", "user_role": "candidate"}'
```