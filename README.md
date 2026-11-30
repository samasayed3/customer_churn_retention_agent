# TeleNova AI — Customer Churn Retention Copilot

An end-to-end **Agentic AI Customer Retention Copilot** built with **LangGraph**, **Neo4j**, **ChromaDB**, **Scikit-Learn**, **FastAPI**, and a modern interactive web dashboard.

The system predicts customer churn risk, queries a graph database for personalized retention offers, retrieves exact terms and caveats from company policy documents via RAG, and validates offer eligibility before generating grounded recommendations.

---

## Key Features

- **Autonomous Multi-Tool LangGraph Agent:** Orchestrates ML inference, graph traversal, and policy RAG with strict schema validation and zero chain-of-thought leakage.
- **ML Churn Risk Scoring:** Predicts churn probability, risk tier (`Low`, `Medium`, `High`), decision threshold comparison, and key risk drivers, plus side-by-side **What-If Scenario Comparison**.
- **Neo4j Retention Knowledge Graph:** Models relationships between subscription plans, customer segments, retention offers, and eligibility constraints, rendered live in the UI using **Cytoscape.js**.
- **Policy RAG (ChromaDB):** Semantic search over TeleNova policy documents (`cancellation_policy.txt`, `retention_offers.txt`, `contract_policy.txt`, `billing_and_payment_policy.txt`, `service_guidelines.txt`) to surface terms, fees, and caveats with source citations.
- **Interactive Copilot Dashboard:**
  - Real-time Server-Sent Events (`SSE`) streaming of LangGraph execution traces and tool payloads.
  - Interactive customer parameter sliders & dropdowns (`Tenure`, `Monthly Charges`, `Contract`, `Internet Service`, `Payment Method`, `Tech Support`).
  - Persistent multi-session chat history (`localStorage`) automatically synchronized with the FastAPI backend.

---

## Architecture Overview

```text
User / Web Dashboard (frontend/index.html)
        │  SSE Stream (/chat/stream) + Session History
        ▼
FastAPI Backend (api/server.py)
        │
        ▼
LangGraph State Machine (agent/graph.py)
   ├──► predict_churn / compare_scenarios  ──► Scikit-Learn Model (ml_model/)
   ├──► query_retention_graph              ──► Neo4j Knowledge Graph (graph_db/)
   └──► search_policies                    ──► ChromaDB Vector Store (vector_db/)
```

---

## Project Structure

```text
customer_churn_retention_agent/
├── agent/                  # LangGraph state machine, prompts, tools, and error handling
├── api/                    # FastAPI server with SSE streaming & session restoration
├── data/
│   ├── policies/           # Company policy text files for RAG ingestion
│   ├── telco/              # Telco Customer Churn dataset
│   └── shared_schema.json  # Single source of truth for features, segments, plans, and rules
├── docs/                   # Architecture & graph model diagrams
├── frontend/
│   └── index.html          # Interactive Tailwind + Cytoscape.js Copilot Dashboard
├── graph_db/               # Neo4j graph builder and Cypher query handlers
├── ml_model/               # Feature engineering, training, evaluation, and inference
├── tests/                  # Pytest suite covering agent, graph, ML, and vector search
├── vector_db/              # ChromaDB indexing and semantic retrieval
├── config.py               # Centralized environment & path configuration
├── docker-compose.yml      # Neo4j container setup
└── requirements.txt        # Python dependencies
```

---

## Setup & Installation

### 1. Clone & Create Virtual Environment
```bash
git clone <your-repo-url>
cd customer_churn_retention_agent
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```env
GEMINI_API_KEY=your_google_gemini_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password
```

### 3. Start Databases & Build Indexes
1. **Start Neo4j** (via Docker or Neo4j Desktop):
   ```bash
   docker-compose up -d
   ```
2. **Populate Neo4j Graph & ChromaDB Vector Store** (if not already built):
   ```bash
   python -m graph_db.build_graph
   python -m vector_db.build_vectordb
   ```

---

## Running the Application

1. **Start the FastAPI Backend:**
   ```bash
   uvicorn api.server:app --reload
   ```
   The API will run at `[http://127.0.0.1:8000](http://127.0.0.1:8000)`.

2. **Open the Web Dashboard:**
   Open `frontend/index.html` using VS Code **Live Server** (`[http://127.0.0.1:5500/frontend/index.html](http://127.0.0.1:5500/frontend/index.html)`) or any local HTTP server.

---

## Running Tests

```bash
pytest
```