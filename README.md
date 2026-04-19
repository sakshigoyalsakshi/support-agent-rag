# Support Agent RAG

An agentic customer support system built on RAG. Given a support ticket, the agent searches FastAPI documentation and past resolved tickets, scores its confidence, and either resolves the ticket automatically or escalates it to a human with a summary and suggested answer.

---

## How it works

```
User submits ticket
       ↓
Agent searches FastAPI docs (search_docs tool)
       ↓
Agent searches past resolved tickets (search_tickets tool)
       ↓
LLM scores confidence (1–10) based on gathered context
       ↓
Confidence ≥ 7  →  Resolved: returns answer to user
Confidence < 7  →  Escalated: returns summary + suggested answer to human agent
```

The agent can call each search tool multiple times if the first result is insufficient. The two-step design (search phase → decision phase) keeps retrieval and generation separate, making each step independently inspectable.

---

## Project Structure

```
support-agent-rag/
├── src/
│   ├── ingestion/
│   │   └── ingest.py          # loads docs + tickets into ChromaDB
│   ├── tools/
│   │   └── search_tools.py    # search_docs and search_tickets LangChain tools
│   ├── agent/
│   │   └── agent.py           # agent loop + confidence scoring + escalation
│   └── eval/
│       └── app.py             # Streamlit UI (customer view + agent view)
├── data/
│   ├── docs/                  # FastAPI docs (cloned from GitHub)
│   └── tickets/
│       ├── generate_tickets.py  # GPT-generated synthetic tickets
│       └── tickets.json         # 40 synthetic FastAPI support tickets
├── vectorstore/               # ChromaDB collections (docs + tickets)
├── requirements.txt
└── .env                       # OPENAI_API_KEY (not committed)
```

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/support-agent-rag
cd support-agent-rag
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=sk-...
```

Clone the FastAPI docs:
```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git data/docs/fastapi_repo
git -C data/docs/fastapi_repo sparse-checkout set docs/en/docs
```

Run ingestion (once):
```bash
python src/ingestion/ingest.py
```

---

## Running

**CLI:**
```bash
python src/agent/agent.py
```

**Streamlit UI:**
```bash
streamlit run src/eval/app.py
```

---

## Key Design Decisions

**Two corpora, two tools** — docs and tickets are stored in separate ChromaDB collections and exposed as separate tools. The agent decides which to search and when. Keeping them separate lets you inspect which source contributed to the answer.

**Two-phase flow** — the agent first gathers context (search phase), then a separate LLM call with `with_structured_output` makes the resolve/escalate decision. Separating these prevents the generation step from influencing retrieval.

**Structured output for escalation** — using Pydantic + `with_structured_output` ensures escalations always include a machine-readable `reason`, `summary`, and `suggested_answer` — ready to plug into a ticketing system like Jira or Zendesk.

**Synthetic tickets** — 40 GPT-generated tickets covering 10 FastAPI topics give the agent realistic past-resolution context without needing real customer data.

---

## Stack

| Component | Library |
|---|---|
| Agent orchestration | LangChain + LangGraph |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector store | ChromaDB (2 collections) |
| Structured output | Pydantic + `with_structured_output` |
| UI | Streamlit |
