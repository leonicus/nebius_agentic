# 🤖 Customer Service Data Analyst Agent

An intelligent, conversational data analyst agent built with **LangGraph** that explores and analyzes the [Bitext Customer Service Tagged Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). The agent uses a **ReAct** (Reasoning + Acting) loop, routes queries intelligently, persists conversations across sessions, and maintains per-user profiles — all accessible via a CLI or an **MCP server**.

---

## ✨ Features

| Feature | Description |
|---|---|
| **ReAct Agent Loop** | Iterative reasoning with tool calls, powered by LangGraph's `StateGraph` |
| **Query Routing** | LLM-based classifier routes queries to `structured`, `unstructured`, or `out_of_scope` paths |
| **10 Analysis Tools** | Filter, count, search, sample, recommend, and inspect the dataset through validated tool interfaces |
| **Query Recommender** (Bonus B) | "What should I query next?" with confirm-before-execute flow |
| **Conversation Memory** | SQLite-backed checkpointer preserves full conversation history per session |
| **User Profiles** | LLM-extracted facts (name, preferences, interests) stored per user across sessions |
| **MCP Server** | FastMCP server exposes 8 dataset tools for use with Claude Desktop or any MCP client |
| **Nebius AI Studio** | Uses `meta-llama/Meta-Llama-3.1-70B-Instruct` via the Nebius OpenAI-compatible API |

---

## 🏗️ Architecture Overview

```
┌──────────┐     ┌──────────────┐     ┌────────────────────┐
│          │     │              │     │   Query Router      │
│   User   ├────►│   CLI        ├────►│  (structured /      │
│          │     │  (main.py)   │     │   unstructured /    │
└──────────┘     └──────┬───────┘     │   out_of_scope)     │
                        │             └─────────┬──────────┘
                        │                       │
                        │              ┌────────▼─────────┐
                        │              │   ReAct Agent     │
                        │              │   (LLM + Tools)   │
                        │              └───┬──────────┬────┘
                        │                  │          │
                 ┌──────▼───────┐   ┌──────▼──┐  ┌───▼──────────┐
                 │   Memory     │   │ 10 Tools │  │ Profile      │
                 │  (SQLite     │   │  (pandas │  │ Extractor    │
                 │  Checkpoint) │   │  queries)│  │ (LLM-based)  │
                 └──────────────┘   └─────────┘  └──────────────┘

                 ┌──────────────────────────────────────────────┐
                 │   MCP Server (FastMCP)                       │
                 │   Exposes 8 tools over MCP protocol          │
                 └──────────────────────────────────────────────┘
```

For a detailed architecture breakdown, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## 📋 Prerequisites

- **Python 3.11+**
- **Nebius AI Studio API key** — obtain one from [Nebius AI Studio](https://studio.nebius.com/)

---

## 🚀 Setup Instructions

### 1. Clone the repository

```bash
git clone <repository-url>
cd NebiusPrivate/Assignment3
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your Nebius API key:

```env
NEBIUS_API_KEY=your-nebius-api-key-here
```

---

## 💬 CLI Usage

### Basic usage

```bash
python main.py
```

### With a named session (for conversation persistence)

```bash
python main.py --session my-session
```

### With a user ID (for profile persistence)

```bash
python main.py --user alice
```

### Combined

```bash
python main.py --session my-session --user alice
```

### Special commands

| Command | Description |
|---------|-------------|
| `quit` / `exit` / `q` | Exit the agent |
| `profile` | View the current user's stored profile |
| `clear` | Start a new session (generates a fresh session ID) |
| `recommend` / `suggest` / `what next` | Get a suggested query based on conversation history and profile |

---

## 📝 Example Interactions

```
You: How many rows are in the dataset?
  🔧 Tool: count_rows()
  📊 Result: Row count with no filters: 26872

🤖 Agent: The dataset contains 26,872 rows.

You: What categories are available?
  🔧 Tool: list_unique_values(column='category')
  📊 Result: Column 'category' has 11 unique values: ...

🤖 Agent: There are 11 categories in the dataset: ORDER, ACCOUNT, SHIPPING, ...

You: Show me the distribution of intents in the ORDER category
  🔧 Tool: filter_by_category(category='ORDER')
  🔧 Tool: get_distribution(column='intent', top_n=10)
  📊 Result: Distribution for 'intent' (top 10, total rows: 26872): ...

🤖 Agent: Here's the distribution of intents within the ORDER category...

You: Search for complaints about late delivery
  🔧 Tool: search_text(query='late delivery', column='instruction', max_results=5)
  📊 Result: Found 42 rows containing 'late delivery' in 'instruction'...

🤖 Agent: I found 42 customer messages mentioning "late delivery"...
```

---

## 🔮 Query Recommender (Bonus B)

The agent includes an interactive query recommendation feature. When you're not sure what to explore next, ask for suggestions:

### How to Use
- Type `recommend`, `suggest`, or `what next` as a shortcut
- Or ask naturally: "What should I query next?", "What else can I explore?"

### Example Flow
```
You: recommend

  🔧 Tool: recommend_query(conversation_summary='User has been exploring refund-related data', user_id='alice')
  📊 Result: SUGGESTION: Based on your interest in refund data, you might want to see the distribution of intents within the REFUND category to understand the most common refund-related issues.

🤖 Agent: Based on your interest in refund data, I'd suggest looking at the distribution
of intents within the REFUND category. This would show you the most common refund-related
issues. Should I go ahead and run that analysis?

You: I'd rather see some examples instead

🤖 Agent: Sure! I'd suggest: show 5 example customer queries from the REFUND category.
Want me to go ahead?

You: Yes, do it

  🔧 Tool: get_sample_rows(n=5, category='REFUND')
  📊 Result: Sample of 5 rows (filtered by category='REFUND'):
  ...

🤖 Agent: Here are 5 example customer queries from the REFUND category: ...
```

### Key Behaviors
- **Suggestions are NOT auto-executed** — the agent presents them conversationally
- **Refinement** — you can modify the suggestion before confirming
- **Context-aware** — recommendations use conversation history and your user profile
- **Confirmation required** — the agent waits for "yes", "do it", "go ahead" before executing

---

## 🔌 MCP Server

The project includes a [FastMCP](https://github.com/jlowin/fastmcp) server that exposes the dataset analysis tools over the **Model Context Protocol**, allowing integration with Claude Desktop and other MCP-compatible clients.

### Start the server

```bash
python mcp/server.py
```

### Available MCP tools

| Tool | Description |
|------|-------------|
| `filter_by_intent` | Filter dataset by intent value |
| `filter_by_category` | Filter dataset by category value |
| `count_rows` | Count rows with optional intent/category filters |
| `list_unique_values` | List unique values in a column |
| `get_distribution` | Get frequency distribution for a column |
| `get_sample_rows` | Get random sample rows with optional filters |
| `search_text` | Search for text in instruction/response columns |
| `get_dataset_schema` | Get dataset schema, types, and sample values |

### Connect from Claude Desktop

Add the following to your Claude Desktop MCP configuration (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "customer-service-analyst": {
      "command": "python",
      "args": ["mcp/server.py"],
      "cwd": "/path/to/NebiusPrivate/Assignment3"
    }
  }
}
```

Replace `/path/to/NebiusPrivate/Assignment3` with the absolute path to the project directory. Ensure the virtual environment is activated or use the full path to the Python executable inside `.venv`.

---

## 📊 Dataset

This project uses the **Bitext Customer Service Tagged Training Dataset** from HuggingFace:

> [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

The dataset contains ~27,000 customer service interactions tagged with:

- **`instruction`** — The customer's message
- **`response`** — The agent's response
- **`intent`** — Fine-grained intent label (e.g., `cancel_order`, `get_refund`)
- **`category`** — High-level category (e.g., `ORDER`, `ACCOUNT`, `SHIPPING`)
- **`flags`** — Additional tags/flags for the interaction

The dataset is automatically downloaded from HuggingFace on first run and cached in memory.

---

## 🔧 Tools Reference

| # | Tool | Description | Parameters |
|---|------|-------------|------------|
| 1 | `filter_by_intent` | Filter rows by intent value | `intent: str` |
| 2 | `filter_by_category` | Filter rows by category value | `category: str` |
| 3 | `filter_by_tags` | Filter rows by flags/tags (ANY or ALL) | `tags: list[str]`, `match_all: bool = False` |
| 4 | `count_rows` | Count rows with optional filters | `intent?: str`, `category?: str` |
| 5 | `list_unique_values` | List unique values in a column | `column: str` |
| 6 | `get_distribution` | Value frequency distribution (top N) | `column: str`, `top_n: int = 10` |
| 7 | `get_sample_rows` | Random sample rows (max 20) | `n: int = 5`, `intent?: str`, `category?: str` |
| 8 | `search_text` | Case-insensitive text search | `query: str`, `column: str = "instruction"`, `max_results: int = 5` |
| 9 | `get_dataset_schema` | Dataset schema, types, row count | *(none)* |
| 10 | `recommend_query` | Suggest what to query next based on conversation context and user profile | `conversation_summary`, `user_id` |

All tools use Pydantic input schemas for parameter validation (see [`tools/schemas.py`](tools/schemas.py)).

---

## ⚙️ Configuration

Configuration is managed via environment variables and the [`config.py`](config.py) `Settings` class.

| Variable | Default | Description |
|----------|---------|-------------|
| `NEBIUS_API_KEY` | *(required)* | API key for Nebius AI Studio |
| `NEBIUS_BASE_URL` | `https://api.studio.nebius.com/v1` | Nebius API endpoint |
| `NEBIUS_MODEL` | `meta-llama/Meta-Llama-3.1-70B-Instruct` | LLM model identifier |
| `DATABASE_PATH` | `data/agent.db` | SQLite database path (relative to project root) |
| `MAX_ITERATIONS` | `12` | Maximum ReAct loop iterations before forced stop |
| `DATASET_NAME` | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | HuggingFace dataset identifier |

---

## 🧠 Design Decisions

- **ReAct over Plan-and-Execute**: The ReAct (Reasoning + Acting) pattern was chosen because it naturally supports multi-step tool chaining while maintaining transparency — each reasoning step is visible in the CLI output. Plan-and-execute would add complexity without clear benefit for dataset analysis queries.

- **String-based tool returns**: All tools return formatted strings rather than structured objects. This design choice optimizes for LLM consumption — the agent can directly include tool outputs in its reasoning without serialization overhead, and the outputs are human-readable in the CLI.

- **Separate profile extraction**: User profile facts are extracted via a dedicated LLM call rather than being embedded in the main agent loop. This separation of concerns keeps the agent's system prompt focused on data analysis while allowing profile building to happen transparently.

- **LLM-based query routing**: The router uses an LLM call rather than keyword matching or a classifier model. While this adds latency, it provides more accurate classification of ambiguous queries and naturally handles the nuance between structured data questions and out-of-scope requests.

- **SQLite for all persistence**: Both conversation checkpoints and user profiles use the same SQLite database file. This simplifies deployment (single file to back up) and avoids the operational overhead of PostgreSQL while meeting the persistence-across-restarts requirement.

- **Pandas over SQL**: The dataset is loaded into a pandas DataFrame rather than being stored in a database. At ~27K rows, the dataset fits comfortably in memory, and pandas provides more flexible querying capabilities for the diverse tool operations needed.

---

## 📁 Project Structure

```
Assignment3/
├── main.py                  # CLI entry point
├── config.py                # Settings (Nebius API, DB path, model config)
├── requirements.txt         # Dependencies
├── .env.example             # Environment variable template
├── ARCHITECTURE.md          # Detailed architecture document
├── README.md                # This file
├── agent/
│   ├── __init__.py          # Exports build_graph, extract_and_store_profile
│   ├── state.py             # AgentState (MessagesState + query_type, iteration_count, user_id)
│   ├── router.py            # Query router (structured / unstructured / out_of_scope)
│   ├── nodes.py             # Agent node, tool node, out_of_scope, fallback
│   ├── graph.py             # LangGraph StateGraph construction
│   └── profile_extractor.py # LLM-based user fact extraction
├── tools/
│   ├── __init__.py          # Exports get_all_tools()
│   ├── schemas.py           # Pydantic input schemas for all tools
│   ├── structured_tools.py  # 9 @tool functions for dataset analysis
│   └── recommender.py       # Query recommender tool (Bonus B)
├── data/
│   ├── __init__.py
│   └── loader.py            # HuggingFace dataset loader → pandas DataFrame
├── memory/
│   ├── __init__.py          # Exports get_checkpointer, get_profile_store
│   ├── checkpointer.py      # SqliteSaver for LangGraph checkpoints
│   └── user_profile.py      # SQLite-backed user profile store
└── mcp/
    ├── __init__.py
    └── server.py            # FastMCP server exposing 8 tools
```
  