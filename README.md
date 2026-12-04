# Agentic RAG

A production-grade **Agentic Retrieval-Augmented Generation** application built with **LangGraph** and **LangChain**. Features a 7-agent architecture with self-reflective RAG, adaptive routing, hybrid retrieval, and multi-provider LLM support.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Agentic RAG Workflow                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌────────────┐    ┌────────┐   │
│  │  Router  │───▶│ Planner  │───▶│  Retriever │───▶│ Grader│  │
│  └──────────┘    └──────────┘    └────────────┘    └────────┘   │
│       │                                    │                    │
│       ▼                                    ▼                    │
│  ┌──────────┐                      ┌────────────┐               │
│  │Generator │◀───(reflection)─────│   Critic   │               │
│  └──────────┘                      └────────────┘               │
│       │                                                         │
│       ▼                                                         │
│  ┌──────────┐                                                   │
│  │ Guardrail│                                                   │
│  └──────────┘                                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 7-Agent Architecture

| Agent | Role |
|-------|------|
| **Router** | Classifies query: `no_retrieval` / `retrieve` / `multi_step` / `tool_use` |
| **Planner** | Decomposes complex queries into parallel/sequential sub-queries |
| **Retriever** | Executes retrieval strategies (vector, keyword, hybrid, web) |
| **Grader** | Scores document relevance with LLM-based grading |
| **Generator** | Creates answers with citations from retrieved context |
| **Critic** | Self-reflection: critiques answers, suggests improvements (max 3 iterations) |
| **Guardrail** | Safety/policy checks: PII, toxicity, hallucination detection |

## Features

- **Self-Reflective RAG**: Critic agent provides feedback loops (max 3 iterations)
- **Adaptive Routing**: 4 routing modes based on query complexity
- **Hybrid Retrieval**: Qdrant vector + BM25 keyword with RRF fusion
- **Multi-Provider LLMs**: OpenAI, Anthropic, Groq, Ollama with structured output
- **Conversation Memory**: Hierarchical summarization with Redis backend
- **Vector Stores**: Qdrant (primary), Chroma (fallback) with multi-vector support
- **Embeddings**: sentence-transformers (BGE-M3 default), OpenAI, Ollama
- **Evaluation**: RAGAS + custom agentic metrics
- **Deployment**: Docker Compose + Kubernetes (Kustomize)
- **Observability**: Prometheus + Grafana dashboards

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- API keys for LLM providers (at least one)

### 1. Clone & Configure

```bash
git clone https://github.com/Rajagopalhertzian/agentic-rag-project.git
cd agentic-rag-project

# Copy environment template
cp .env.example .env

# Edit .env with your API keys
# Required: at least one of OPENAI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY
# Optional: OLLAMA_BASE_URL for local models
```

### 2. Run with Docker Compose

```bash
# Start all services (API, Qdrant, Chroma, Postgres, Ollama, Prometheus, Grafana, Redis)
docker-compose up -d

# Check health
curl http://localhost:8000/health
```

### 3. Run Locally (Development)

```bash
# Install dependencies
pip install -e ".[dev]"

# Start dependencies only
docker-compose up -d qdrant chroma postgres redis

# Run API
uvicorn agentic_rag.api.main:app --reload --workers 1
```

## Configuration

All configuration via environment variables (see `.env.example`):

### Core Settings
```bash
APP_NAME=agentic-rag
LOG_LEVEL=INFO
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
```

### LLM Providers
```bash
# At least one required
LLM__DEFAULT_PROVIDER=openai
LLM__OPENAI_API_KEY=sk-...
LLM__OPENAI_MODEL=gpt-4o-mini

LLM__ANTHROPIC_API_KEY=sk-ant-...
LLM__ANTHROPIC_MODEL=claude-3-haiku-20240307

LLM__GROQ_API_KEY=gsk_...
LLM__GROQ_MODEL=llama-3.1-70b-versatile

LLM__OLLAMA_BASE_URL=http://localhost:11434
LLM__OLLAMA_MODEL=llama3.1
```

### Vector Store
```bash
VECTOR_STORE__TYPE=qdrant
VECTOR_STORE__QDRANT_HOST=localhost
VECTOR_STORE__QDRANT_PORT=6333
VECTOR_STORE__QDRANT_COLLECTION=documents
```

### Retrieval
```bash
RETRIEVAL__TOP_K=10
RETRIEVAL__RRF_K=60
RETRIEVAL__HYBRID_VECTOR_WEIGHT=0.6
RETRIEVAL__HYBRID_KEYWORD_WEIGHT=0.4
```

### Reflection
```bash
REFLECTION__MAX_ITERATIONS=3
REFLECTION__CRITIC_THRESHOLD=0.7
```

## API Usage

### Query (Non-Streaming)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is machine learning?",
    "conversation_id": "conv-1",
    "top_k": 10,
    "filters": {"category": "tech"}
  }'
```

**Response:**
```json
{
  "answer": "Machine learning is a subset of AI...",
  "citations": [
    {"doc_id": "doc-1", "text": "ML is a method of...", "score": 0.92}
  ],
  "confidence": 0.91,
  "iterations": 1,
  "route": "retrieve",
  "guardrail_violations": null
}
```

### Query (Streaming - NDJSON)

```bash
curl -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "What is ML?", "conversation_id": "conv-1"}'
```

**Response (NDJSON):**
```json
{"type": "token", "content": "Machine"}
{"type": "token", "content": " learning"}
{"type": "token", "content": " is"}
...
{"type": "final", "answer": "Machine learning is...", "citations": [...], "confidence": 0.91}
```

### Health Check

```bash
curl http://localhost:8000/health
```

## Ingesting Documents

### Via Python API

```python
from agentic_rag.ingestion.pipeline import DocumentProcessor

processor = DocumentProcessor(
    vector_store_type="qdrant",
    collection_name="documents"
)

# Process text
doc_ids = await processor.process_text(
    "Your document content here...",
    metadata={"source": "manual", "category": "tech"}
)

# Process file (txt, pdf, md)
doc_ids = await processor.process_file("path/to/document.pdf")

# Batch process
doc_ids = await processor.process_batch([
    "Doc 1 content...",
    "Doc 2 content...",
], metadata={"source": "batch"})
```

### Supported Formats
- Text (.txt)
- Markdown (.md)
- PDF (.pdf) - via pypdf
- More formats easily extensible

## Evaluation

Run evaluation suite:

```bash
# Install evaluation dependencies
pip install -e ".[eval]"

# Run RAGAS evaluation
python -m agentic_rag.evaluation.framework \
  --dataset data/eval_dataset.json \
  --output results/eval_report.json
```

### Custom Metrics
- **Context Utilization**: How well retrieved context is used
- **Ground Truth Overlap**: Overlap with expected answers
- **Citation Accuracy**: Correctness of citations
- **Reflection Quality**: Critic feedback effectiveness

## Deployment

### Kubernetes (Production)

```bash
# Apply base + production overlay
kubectl apply -k k8s/overlays/prod

# Check deployment
kubectl get pods -n agentic-rag-prod
kubectl get hpa -n agentic-rag-prod
```

**Production features:**
- 3+ replicas with HPA (CPU 70%, Memory 80%)
- Rolling updates (maxSurge=1, maxUnavailable=0)
- Resource limits: 4Gi memory, 2 CPU
- Prometheus metrics enabled

### Development Overlay

```bash
kubectl apply -k k8s/overlays/dev
```

### Docker Image

```bash
# Build
docker build -t agentic-rag:latest .

# Run
docker run -p 8000:8000 --env-file .env agentic-rag:latest
```

## Monitoring

### Prometheus Metrics
Available at `/metrics` endpoint:
- `http_requests_total` - Request count by method/path/status
- `http_request_duration_seconds` - Latency histogram
- `agentic_rag_query_duration_seconds` - Query processing time
- `agentic_rag_reflection_iterations` - Reflection loop count
- `agentic_rag_retrieval_top_k` - Retrieved documents count

### Grafana Dashboard
Access at `http://localhost:3000` (admin/admin)
- Pre-configured Agentic RAG dashboard
- API latency, error rates, throughput
- Qdrant collection stats
- Container resource usage

## Project Structure

```
agentic-rag-project/
├── src/agentic_rag/
│   ├── config.py              # Pydantic settings
│   ├── api/main.py            # FastAPI endpoints
│   ├── agents/                # 7 agents
│   │   ├── base.py            # Base agent class
│   │   ├── state.py           # AgentState + outputs
│   │   ├── router.py          # Query router
│   │   ├── planner.py         # Query planner
│   │   ├── retriever_agent.py # Retrieval executor
│   │   ├── grader.py          # Relevance grader
│   │   ├── generator.py       # Answer generator
│   │   ├── critic.py          # Self-reflection critic
│   │   └── guardrail.py       # Safety guardrail
│   ├── graph/workflow.py      # LangGraph workflow
│   ├── retrieval/             # Retrieval layer
│   │   ├── base.py            # Base retriever
│   │   ├── vector.py          # Vector retriever
│   │   ├── keyword.py         # BM25 retriever
│   │   ├── hybrid.py          # Hybrid (RRF) retriever
│   │   └── web.py             # Web search retriever
│   ├── vectorstores/          # Vector store implementations
│   │   ├── base.py            # Abstract interfaces
│   │   ├── qdrant.py          # Qdrant implementation
│   │   └── chroma.py          # Chroma implementation
│   ├── ingestion/pipeline.py  # Document processor
│   └── evaluation/framework.py # RAGAS + custom metrics
├── tests/
│   ├── unit/                  # Unit tests
│   └── integration/           # Integration tests
├── k8s/
│   ├── base/                  # Base K8s manifests
│   ├── overlays/dev/          # Dev overlay
│   └── overlays/prod/         # Prod overlay + HPA
├── monitoring/
│   ├── prometheus.yml         # Prometheus config
│   └── grafana/               # Grafana datasource + dashboard
├── .github/workflows/
│   ├── ci.yml                 # CI pipeline
│   └── cd.yml                 # CD release pipeline
├── docker-compose.yml         # Local development stack
├── Dockerfile                 # Multi-stage build
├── pyproject.toml             # Dependencies
└── .env.example               # Environment template
```

## Testing

```bash
# Unit tests
pytest tests/unit -v --cov=src/agentic_rag --cov-fail-under=80

# Integration tests (requires services)
pytest tests/integration -v

# All tests
pytest -v
```

## CI/CD

### GitHub Actions Workflows

- **CI** (`.github/workflows/ci.yml`):
  - Lint (Ruff), Type Check (mypy)
  - Unit tests (80% coverage)
  - Integration tests (with service containers)
  - Docker build & push to GHCR

- **CD** (`.github/workflows/cd.yml`):
  - Triggered on version tags (`v*`)
  - Creates GitHub Release
  - Builds & pushes versioned Docker images
  - Deploys to production (manual approval)

### Required Secrets
```
OPENAI_API_KEY
ANTHROPIC_API_KEY
GROQ_API_KEY
KUBECONFIG_STAGING
KUBECONFIG_PRODUCTION
```

## Development

### Code Style
```bash
# Format
ruff format src/ tests/

# Lint
ruff check src/ tests/

# Type check
mypy src/agentic_rag --strict
```

### Adding New Agents
1. Create agent in `src/agentic_rag/agents/`
2. Define output model in `state.py`
3. Register in `agents/__init__.py`
4. Add to workflow in `graph/workflow.py`

### Adding Retrievers
1. Implement `BaseRetriever` in `retrieval/`
2. Register in `retrieval/__init__.py`
3. Update `RetrieverFactory`

## Troubleshooting

### Common Issues

**Qdrant Connection Failed**
```bash
# Check Qdrant is running
curl http://localhost:6333/health

# Verify config
echo $VECTOR_STORE__QDRANT_HOST
echo $VECTOR_STORE__QDRANT_PORT
```

**LLM Provider Errors**
```bash
# Verify API keys are set
grep LLM__ .env

# Check model names
# OpenAI: gpt-4o, gpt-4o-mini, gpt-4-turbo
# Anthropic: claude-3-opus, claude-3-sonnet, claude-3-haiku
# Groq: llama-3.1-70b, llama-3.1-8b, mixtral-8x7b
```

**High Memory Usage**
- Reduce `RETRIEVAL__TOP_K`
- Lower `API_WORKERS`
- Check chunk size in ingestion

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## Acknowledgments

- [LangGraph](https://github.com/langchain-ai/langgraph) - Stateful multi-agent orchestration
- [LangChain](https://github.com/langchain-ai/langchain) - LLM application framework
- [Qdrant](https://qdrant.tech/) - Vector database
- [RAGAS](https://github.com/explodinggradients/ragas) - RAG evaluation
- [sentence-transformers](https://www.sbert.net/) - Embeddings
