## A2A (Agent-to-Agent) Demo

This demo showcases a small hub-and-spoke agentic system with:

- Front desk API (FastAPI)
- Directory (service registry) of agents
- Router that selects an agent in two modes: rules or LLM
- Four specialist agents:
  - MathAgent: safe arithmetic
  - SummarizerAgent: short extractive summaries
  - WikiAgent: topic blurb that delegates to SummarizerAgent (proves agent-to-agent)
  - MedicalQAAgent: generic, safety-first answers with disclaimer

### What this proves

- **Hub + specialists**: A small but complete system with routing
- **A2A hop**: `WikiAgent` delegates to `SummarizerAgent`
- **Pluggable router**: keyword rules or an OpenAI model

### Setup

1) Python 3.11+
2) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

3) Install dependencies

```powershell
pip install -r requirements.txt
```

4) Configure environment

- Copy `.env.example` to `.env`
- For rules mode (default), you don't need any keys
- For LLM mode, set `OPENAI_API_KEY` and `ROUTER_MODE=llm`

```
OPENAI_API_KEY=your_key_here
ROUTER_MODE=llm
WIKI_USE_LLM=1  # optional: let WikiAgent generate blurbs for unknown topics
```

Notes:

- Do not pass a `proxies` argument to the OpenAI client. If you require a proxy, use the standard `HTTP_PROXY`/`HTTPS_PROXY` environment variables.
- Keys must live only in `.env` and should never be committed.

### Run the API

```powershell
uvicorn a2a_demo.app:api --reload
```

Endpoints:

- `GET /healthz` → `{ "ok": true }`
- `GET /agents` → list of registered agents
- `POST /ask` → `{ text: str, user_id?: str }` → returns `{ routed_to, result }`

Optional fields for `/ask`:
- `plan`: a sequence plan for the `PlanExecutor`. Example: `["wiki", ["summarizer", "math"]]` (runs wiki, then summarizer and math in parallel on the same input/context)
- `trace`: `true` to return a simple trace array with timing per step

Example requests (described):

- Ask: "What is A2A?" → routes to wiki, internally summarizes the topic → response includes `routed_to: "wiki"` and a short summary
- Ask: "calculate 12 * 7 / 3" → routes to math → returns a numeric result
- Ask: "symptoms of dehydration" → routes to medical_qa → includes an explicit disclaimer

### CLI mode

Run the script with a single argument and it prints a JSON result for the text:

```powershell
python -m a2a_demo.app "what is A2A?"
```

### UI (Streamlit)

```powershell
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run ui/streamlit_app.py
```

- Defaults to API at `http://127.0.0.1:8000`
- In the sidebar, switch Router Mode (rules/llm), enable trace, and build multi-stage plans.
- Tabs: Ask & Plan, Agents Explorer, Response & Trace.
- Shows ExplainMath steps, timeline of trace, and pretty JSON.

### Architecture

Images live in `docs/`. Generate/update them locally (see commands below), and the README displays real PNGs.

![Architecture](docs/architecture.png)

### Request flow

![Request Flow](docs/flow.png)

To regenerate images using Mermaid CLI:

```powershell
npx @mermaid-js/mermaid-cli -i docs/architecture.mmd -o docs/architecture.png
npx @mermaid-js/mermaid-cli -i docs/flow.mmd -o docs/flow.png
```

### Implementation Notes

- LLM mode uses the official `openai` SDK with `OpenAI()` and `gpt-4o-mini`, temperature 0.
- If `ROUTER_MODE=llm` and no `OPENAI_API_KEY` is present, the router gracefully falls back to rules.
- `WikiAgent` can optionally use LLM for unknown topics when `WIKI_USE_LLM=1` and an API key is present.
- Deterministic tests avoid external network calls.


