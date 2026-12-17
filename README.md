# ShopAssist AI — Python E-Commerce Agent Prototype

A lightweight, Python-based e-commerce support and product discovery agent designed for Shopify-style storefronts. It helps shoppers search products, check variant/size inventory, track orders, and answer store policy questions while staying strictly grounded to real store API data.

## Architecture

- **Planner / Reasoning Loop (`app/agent.py`):** Bounded ReAct-style controller (`MAX_STEPS = 3`) that routes user intent to structured tools, caches identical tool calls within a session, and enforces strict ID/price grounding with clean human-handoff fallbacks.
- **Tools & Validation (`app/tools.py`, `app/schemas.py`):** Four REST-ready tools (`search_catalog`, `check_inventory`, `lookup_order`, `get_store_policy`) validated with Pydantic v2 schemas before execution.
- **Two-Layer Memory (`app/memory.py`):** SQLite-backed session store combining a rolling 6-turn conversation window with a structured JSON session state (active filters, recently shown product IDs, verified order IDs, and 5-minute TTL tool cache).
- **HTTP API (`app/main.py`):** FastAPI service exposing `/chat`, `/health`, and `/sessions/{session_id}` endpoints.
- **Evaluation Harness (`evals/`):** 40 realistic e-commerce test cases (typos, budget filters, out-of-stock queries, multi-turn follow-ups, invalid order IDs, and policies) verifying tool selection, grounding, step limits, and handoff behavior.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run the API Server

```bash
uvicorn app.main:app --reload
```

Send a test request:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "Show me apparel"}'
```

Follow-up turn using session memory:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-1", "message": "Do you have the second one in medium?"}'
```

### Run the 40-Case Evaluation Harness

```bash
pytest -v
# or without pytest:
python3 -m unittest discover -s evals -v
```

## Project Structure

```text
shopassist-ai/
├── app/
│   ├── agent.py       # Bounded 3-step reasoning loop, caching & grounding
│   ├── main.py        # FastAPI endpoints
│   ├── memory.py      # SQLite rolling history + structured session state
│   ├── schemas.py     # Pydantic input/output validation schemas
│   └── tools.py       # Catalog, inventory, order lookup & policy tools
├── data/
│   └── store_data.json
├── evals/
│   ├── eval_queries.json
│   └── test_eval_harness.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```
