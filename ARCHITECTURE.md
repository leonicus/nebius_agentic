# Assignment 3 — Customer Service Data Analyst Agent

## Architecture Document

---

## 1. Project Structure

```
NebiusPrivate/Assignment3/
├── main.py                  # CLI entry point with --session arg
├── config.py                # Nebius API keys, model config, constants
├── requirements.txt         # Pinned dependencies
├── README.md                # Setup, usage, MCP connection, architecture overview
├── ARCHITECTURE.md          # This document
│
├── agent/
│   ├── __init__.py
│   ├── graph.py             # LangGraph graph definition: nodes, edges, state
│   ├── state.py             # AgentState TypedDict / Pydantic model
│   ├── router.py            # Query Router node: structured / unstructured / out-of-scope
│   └── nodes.py             # Agent node, tool-execution node, fallback node
│
├── tools/
│   ├── __init__.py          # Central tool registry, exports get_all_tools()
│   ├── structured_tools.py  # 9 @tool functions for dataset analysis (includes text search)
│   └── schemas.py           # Pydantic input schemas for every tool
│
├── data/
│   ├── __init__.py
│   └── loader.py            # Load Bitext dataset via HuggingFace datasets lib
│
├── memory/
│   ├── __init__.py
│   ├── checkpointer.py      # SqliteSaver setup for LangGraph checkpoints
│   └── user_profile.py      # Per-user profile store: distilled facts in SQLite
│
├── mcp/
│   ├── __init__.py
│   └── server.py            # FastMCP server exposing tools
│
└── db/
    └── agent.db             # SQLite database file (auto-created at runtime)
```

---

## 2. Component Design

### 2.1 [`main.py`](main.py)

**Responsibility:** CLI entry point.

- Parses CLI arguments: `--session <session_id>` for conversation continuity.
- Initializes the LangGraph agent graph with checkpointer.
- Runs an interactive REPL loop: reads user input, invokes the graph, prints tool calls / observations / final answer.
- Handles `Ctrl+C` / `exit` gracefully.

**Interface:**
```
python main.py                    # new ephemeral session
python main.py --session user42   # resume or create session "user42"
```

### 2.2 [`config.py`](config.py)

**Responsibility:** Centralized configuration.

- Reads `NEBIUS_API_KEY` from environment variable.
- Defines Nebius-compatible OpenAI endpoint URL.
- Defines model name (e.g., `meta-llama/Meta-Llama-3.1-70B-Instruct`).
- Constants: `MAX_ITERATIONS = 12`, `DB_PATH`, `DATASET_NAME`.

### 2.3 [`agent/graph.py`](agent/graph.py)

**Responsibility:** Defines and compiles the LangGraph `StateGraph`.

- Builds the graph with nodes: `router`, `agent`, `tools`, `fallback`.
- Wires conditional edges based on router classification and agent decisions.
- Accepts a checkpointer for memory persistence.
- Returns a compiled `CompiledGraph` ready for invocation.

### 2.4 [`agent/state.py`](agent/state.py)

**Responsibility:** Defines the `AgentState` TypedDict used across all graph nodes.

- Fields: `messages`, `query_type`, `iteration_count`, `user_id`, `user_profile`.

### 2.5 [`agent/router.py`](agent/router.py)

**Responsibility:** Query Router node — classifies each user query.

- Uses an LLM call with a classification prompt.
- Returns one of: `structured`, `unstructured`, `out-of-scope`.
- Updates `state.query_type`.

### 2.6 [`agent/nodes.py`](agent/nodes.py)

**Responsibility:** Core graph nodes.

- `agent_node`: Calls the LLM with tool bindings; decides next action.
- `tool_node`: Executes the selected tool and returns observation.
- `fallback_node`: Triggered when `iteration_count >= MAX_ITERATIONS`; returns a graceful message.

### 2.7 [`tools/__init__.py`](tools/__init__.py)

**Responsibility:** Central tool registry; collects all tools into a single list via `get_all_tools()`.

### 2.8 [`tools/structured_tools.py`](tools/structured_tools.py)

**Responsibility:** All 9 `@tool` functions for dataset analysis, including both structured DataFrame operations (filter, count, aggregate) and text search (`search_text`).

### 2.9 [`tools/schemas.py`](tools/schemas.py)

**Responsibility:** All Pydantic `BaseModel` classes for tool inputs and outputs.

### 2.11 [`data/loader.py`](data/loader.py)

**Responsibility:** Loads the Bitext dataset from HuggingFace and converts to a pandas DataFrame. Cached as a module-level singleton.

### 2.11 [`memory/checkpointer.py`](memory/checkpointer.py)

**Responsibility:** Creates and configures `SqliteSaver` (synchronous via `sqlite3`) for LangGraph checkpoint persistence.

### 2.12 [`memory/user_profile.py`](memory/user_profile.py)

**Responsibility:** Manages per-user profile storage in SQLite. Stores distilled facts as JSON. Provides `get_facts()`, `add_fact()`, `set_facts()`, `get_profile_summary()`.

### 2.13 [`mcp/server.py`](mcp/server.py)

**Responsibility:** FastMCP server that exposes selected tools as MCP-compatible endpoints.

---

## 3. LangGraph Graph Design

### 3.1 State Schema

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    query_type: str                # "structured" | "unstructured" | "out-of-scope"
    iteration_count: int           # tracks tool-call loops
    user_id: str                   # from --session CLI arg
    user_profile: dict             # distilled user facts loaded from DB
```

### 3.2 Graph Nodes

| Node | Function | Description |
|------|----------|-------------|
| `router` | `router_node()` | Classifies the query; sets `query_type` |
| `agent` | `agent_node()` | Calls LLM with bound tools; produces tool call or final answer |
| `tools` | `tool_node()` | Executes the tool call; returns observation as ToolMessage |
| `fallback` | `fallback_node()` | Returns graceful max-iteration message |

### 3.3 Graph Edges

```mermaid
graph TD
    START([__start__]) --> router[Router Node]
    router -->|out-of-scope| decline[Decline Politely]
    router -->|structured / unstructured| agent[Agent Node]
    agent -->|tool_call| check_iter{Iteration < MAX?}
    check_iter -->|yes| tools[Tool Node]
    check_iter -->|no| fallback[Fallback Node]
    tools --> agent
    agent -->|final_answer| END([__end__])
    decline --> END
    fallback --> END
```

### 3.4 Conditional Edge Logic

1. **After `router`:**
   - If `query_type == "out-of-scope"` → route to a decline response (agent generates a polite refusal).
   - Else → route to `agent`.

2. **After `agent`:**
   - If the last message has `tool_calls` → check iteration count.
     - If `iteration_count < MAX_ITERATIONS` → route to `tools`.
     - Else → route to `fallback`.
   - If the last message is a final text response → route to `END`.

3. **After `tools`:**
   - Always → route back to `agent` (ReAct loop).

---

## 4. Tool Inventory

### 4.1 Structured Data Tools

#### `filter_by_intent`
- **Description:** Filter dataset rows by a specific customer intent value.
- **Input Schema:**
  ```python
  class FilterByIntentInput(BaseModel):
      intent: str = Field(description="Intent to filter by, e.g. get_refund, track_order")
  ```
- **Return:** `list[dict]` — matching rows as dictionaries.

#### `filter_by_category`
- **Description:** Filter dataset rows by category.
- **Input Schema:**
  ```python
  class FilterByCategoryInput(BaseModel):
      category: str = Field(description="Category to filter by, e.g. REFUND, ORDER")
  ```
- **Return:** `list[dict]` — matching rows.

#### `filter_by_tags`
- **Description:** Filter dataset rows by one or more tags.
- **Input Schema:**
  ```python
  class FilterByTagsInput(BaseModel):
      tags: list[str] = Field(description="List of tags to filter by")
  ```
- **Return:** `list[dict]` — matching rows.

#### `count_rows`
- **Description:** Count the number of rows, optionally filtered by intent and/or category.
- **Input Schema:**
  ```python
  class CountRowsInput(BaseModel):
      intent: Optional[str] = Field(default=None, description="Optional intent filter")
      category: Optional[str] = Field(default=None, description="Optional category filter")
  ```
- **Return:** `int` — row count.

#### `list_unique_values`
- **Description:** List all unique values in a specified column.
- **Input Schema:**
  ```python
  class ListUniqueValuesInput(BaseModel):
      column: str = Field(description="Column name: intent, category, tag")
  ```
- **Return:** `list[str]` — unique values.

#### `get_intent_distribution`
- **Description:** Get the distribution of intents (count per intent).
- **Input Schema:**
  ```python
  class GetIntentDistributionInput(BaseModel):
      top_n: Optional[int] = Field(default=None, description="Return only top N intents")
  ```
- **Return:** `dict[str, int]` — intent to count mapping.

#### `get_category_distribution`
- **Description:** Get the distribution of categories.
- **Input Schema:**
  ```python
  class GetCategoryDistributionInput(BaseModel):
      top_n: Optional[int] = Field(default=None, description="Return only top N categories")
  ```
- **Return:** `dict[str, int]` — category to count mapping.

#### `get_sample_rows`
- **Description:** Get a random sample of rows, optionally filtered.
- **Input Schema:**
  ```python
  class GetSampleRowsInput(BaseModel):
      n: int = Field(default=5, description="Number of sample rows")
      intent: Optional[str] = Field(default=None, description="Optional intent filter")
      category: Optional[str] = Field(default=None, description="Optional category filter")
  ```
- **Return:** `list[dict]` — sample rows.

#### `get_dataset_schema`
- **Description:** Return the column names and their data types.
- **Input Schema:**
  ```python
  class GetDatasetSchemaInput(BaseModel):
      pass  # No input needed
  ```
- **Return:** `dict[str, str]` — column name to dtype mapping.

### 4.2 Unstructured Data Tools

#### `search_instructions`
- **Description:** Search the instruction column for rows containing a keyword or phrase.
- **Input Schema:**
  ```python
  class SearchInstructionsInput(BaseModel):
      query: str = Field(description="Search term or phrase")
      max_results: int = Field(default=10, description="Maximum results to return")
  ```
- **Return:** `list[dict]` — matching rows.

#### `search_responses`
- **Description:** Search the response column for rows containing a keyword or phrase.
- **Input Schema:**
  ```python
  class SearchResponsesInput(BaseModel):
      query: str = Field(description="Search term or phrase")
      max_results: int = Field(default=10, description="Maximum results to return")
  ```
- **Return:** `list[dict]` — matching rows.

---

## 5. Query Router Design

### 5.1 Classification Strategy

The router uses a **single LLM call** with a structured classification prompt. The LLM is instructed to output exactly one of three labels.

### 5.2 Classification Categories

| Category | Description | Example Queries |
|----------|-------------|-----------------|
| `structured` | Questions about dataset statistics, counts, distributions, filtering by known columns | "How many refund intents are there?", "What are the top 5 categories?" |
| `unstructured` | Questions requiring free-text search over instruction/response content | "Find examples about shipping delays", "Show me complaints about billing" |
| `out-of-scope` | Questions unrelated to the customer service dataset | "What is the weather?", "Write me a poem" |

### 5.3 Router Prompt Template

```
You are a query classifier for a customer service dataset analysis agent.

Classify the user query into exactly one category:
- "structured": The query asks about dataset statistics, counts, distributions,
  filtering by intent/category/tag, or dataset schema information.
- "unstructured": The query asks to search or find specific examples, phrases,
  or content within the customer service instructions or responses.
- "out-of-scope": The query is unrelated to analyzing the customer service dataset.

Respond with ONLY the category name, nothing else.

User query: {query}
```

### 5.4 Router Node Implementation

- Invokes the LLM with the classification prompt.
- Parses the response to extract the category label.
- Sets `state["query_type"]` to the parsed label.
- If `out-of-scope`, the agent node will generate a polite decline using a system prompt instruction.

---

## 6. Memory Architecture

### 6.1 Conversation Memory (Task 2a)

**Technology:** LangGraph `SqliteSaver` backed by synchronous `sqlite3`.

**How it works:**
- The `SqliteSaver` is initialized with a path to [`db/agent.db`](db/agent.db).
- Each graph invocation uses a `config` dict with `configurable.thread_id` set to the session ID from `--session`.
- LangGraph automatically persists the full message history (checkpoints) to SQLite after each graph step.
- On restart, invoking the graph with the same `thread_id` restores the full conversation history.
- Follow-up queries work naturally because the LLM sees the full prior message history.

**Checkpoint config:**
```python
config = {
    "configurable": {
        "thread_id": session_id  # from --session CLI arg
    }
}
```

### 6.2 User Profile Memory (Task 2b)

**Technology:** Custom SQLite table via synchronous `sqlite3`.

**Schema:**
```sql
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    facts TEXT NOT NULL DEFAULT '[]',   -- JSON array of distilled facts
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**How it works:**
1. At session start, the user profile is loaded from SQLite and injected into the system prompt.
2. After each conversation turn, the agent evaluates whether new facts about the user were revealed (e.g., name, preferences, role).
3. New facts are distilled via an LLM call and appended to the profile.
4. The profile is persisted back to SQLite.
5. When the user asks "What do you remember about me?", the agent reads the profile facts and responds.

**Profile Manager Interface:**
```python
class UserProfileStore:
    def get_facts(user_id: str) -> list[str]
    def add_fact(user_id: str, fact: str) -> None
    def set_facts(user_id: str, facts: list[str]) -> None
    def get_profile_summary(user_id: str) -> str
```

**Fact Distillation Prompt:**
```
Given the conversation below, extract any new personal facts about the user
that should be remembered for future sessions. Facts might include:
- Their name or role
- Their preferences or interests
- Topics they frequently ask about
- Any explicit requests to remember something

Return a JSON array of fact strings. Return [] if no new facts.
```

---

## 7. MCP Server Design

### 7.1 Exposed Tools

The FastMCP server exposes at least 3 tools from the structured/unstructured tool set:

| MCP Tool Name | Maps To | Description |
|---------------|---------|-------------|
| `filter_by_intent` | `tools.structured.filter_by_intent` | Filter dataset by intent |
| `count_rows` | `tools.structured.count_rows` | Count rows with optional filters |
| `search_instructions` | `tools.unstructured.search_instructions` | Free-text search over instructions |
| `get_intent_distribution` | `tools.structured.get_intent_distribution` | Get intent frequency distribution |
| `list_unique_values` | `tools.structured.list_unique_values` | List unique column values |

### 7.2 Server Implementation

```python
# mcp/server.py
from fastmcp import FastMCP

mcp = FastMCP("CustomerServiceAnalyst")

@mcp.tool()
def filter_by_intent(intent: str) -> list[dict]:
    """Filter dataset rows by customer intent."""
    ...

@mcp.tool()
def count_rows(intent: str | None = None, category: str | None = None) -> int:
    """Count rows with optional intent/category filters."""
    ...

@mcp.tool()
def search_instructions(query: str, max_results: int = 10) -> list[dict]:
    """Search instruction text for matching phrases."""
    ...
```

### 7.3 Running the MCP Server

```bash
# Start the MCP server (stdio transport)
python -m mcp.server

# Or with uvicorn for SSE transport
uvicorn mcp.server:mcp.sse_app --host 0.0.0.0 --port 8000
```

### 7.4 Client Connection

Clients connect via MCP protocol. Example with Claude Desktop `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "customer-service-analyst": {
      "command": "python",
      "args": ["-m", "mcp.server"],
      "cwd": "NebiusPrivate/Assignment3"
    }
  }
}
```

---

## 8. Data Flow

### 8.1 End-to-End Flow Diagram

```mermaid
sequenceDiagram
    participant U as User CLI
    participant M as main.py
    participant G as LangGraph
    participant R as Router Node
    participant A as Agent Node
    participant T as Tool Node
    participant D as Dataset
    participant DB as SQLite DB
    participant P as Profile Manager

    U->>M: Input query + --session
    M->>DB: Load checkpoint for session
    M->>P: Load user profile
    M->>G: Invoke graph with state
    G->>R: Route query
    R->>R: LLM classifies query type
    alt out-of-scope
        R->>A: Set query_type = out-of-scope
        A->>U: Polite decline
    else structured or unstructured
        R->>A: Set query_type
        loop ReAct Loop - max 12 iterations
            A->>A: LLM decides tool call or final answer
            alt tool_call
                A->>T: Execute tool
                T->>D: Query dataset
                D->>T: Return results
                T->>A: ToolMessage with observation
            else final_answer
                A->>M: Return response
            end
        end
    end
    M->>P: Distill and save new user facts
    M->>DB: Checkpoint saved automatically
    M->>U: Print response with reasoning
```

### 8.2 CLI Output Format

```
You: How many refund-related intents are there?

🔀 Router: structured

🔧 Tool Call: count_rows(intent="get_refund")
📊 Observation: 1234

🤖 Agent: There are 1,234 rows with the "get_refund" intent in the dataset.
```

### 8.3 Multi-Step Reasoning Example

```
You: What percentage of the dataset is about refunds?

🔀 Router: structured

🔧 Tool Call [1/2]: count_rows(intent="get_refund")
📊 Observation: 1234

🔧 Tool Call [2/2]: count_rows()
📊 Observation: 8175

🤖 Agent: Refund-related queries make up approximately 15.1% of the dataset
   (1,234 out of 8,175 total rows).
```

---

## 9. Configuration

### 9.1 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `NEBIUS_API_KEY` | Yes | API key for Nebius Token Factory |

### 9.2 [`config.py`](config.py) Constants

```python
import os

# Nebius / OpenAI-compatible settings
NEBIUS_API_KEY = os.environ["NEBIUS_API_KEY"]
NEBIUS_API_BASE = "https://api.studio.nebius.com/v1/"
MODEL_NAME = "meta-llama/Meta-Llama-3.1-70B-Instruct"

# Agent settings
MAX_ITERATIONS = 12

# Dataset
DATASET_NAME = "bitext/Bitext-customer-service-tagged-training-dataset-27K"

# Database
DB_PATH = "db/agent.db"
```

### 9.3 LLM Client Setup

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=NEBIUS_API_KEY,
    base_url=NEBIUS_API_BASE,
    temperature=0,
)
```

---

## 10. Dependencies

### [`requirements.txt`](requirements.txt)

```
langgraph>=0.2.0
langchain>=0.3.0
langchain-openai>=0.2.0
langchain-core>=0.3.0
datasets>=3.0.0
pandas>=2.2.0
pydantic>=2.9.0
fastmcp>=2.0.0
aiosqlite>=0.20.0
python-dotenv>=1.0.0
```

---

## 11. Key Design Decisions

### 11.1 Why a Dedicated Router Node?

Rather than letting the agent self-classify, a dedicated router node:
- Provides a clear separation of concerns.
- Allows the classification prompt to be tuned independently.
- Makes the graph structure explicit and testable.
- Satisfies the 15-point rubric requirement for a dedicated router.

### 11.2 Why SQLite for Both Checkpoints and Profiles?

- Single dependency (`sqlite3`) for all persistence.
- No external database server needed — fully self-contained.
- LangGraph's `SqliteSaver` is purpose-built for this use case.
- User profiles share the same DB file but use a separate table.

### 11.3 Why Separate Structured vs. Unstructured Tools?

- Structured tools operate on DataFrame columns (filter, count, aggregate) — deterministic and fast.
- Unstructured tools do text search over free-text fields — different semantics.
- The router can hint which tool category is relevant, but the agent can use any tool regardless.

### 11.4 Why pandas for Data Operations?

- The Bitext dataset (~27K rows) fits comfortably in memory.
- pandas provides expressive, fast operations for filtering, grouping, counting.
- No need for a vector database or search index at this scale.

### 11.5 Max Iterations Strategy

- Set to 12 (within the 10–15 range).
- `iteration_count` is incremented each time the `tools` node executes.
- When the limit is reached, the `fallback` node returns: "I've reached my reasoning limit for this query. Here's what I found so far: [summary of observations]."
- The fallback node summarizes all `ToolMessage` observations collected so far.
