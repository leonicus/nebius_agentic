# Assignment 3 — Code Review Results

**Reviewed:** 2026-05-25  
**Project:** Customer Service Data Analyst Agent  
**Reviewer:** Automated Code Review (Nebius Reviewer)

---

## Executive Summary

The Assignment 3 implementation was reviewed against the grading rubric and general code quality standards. The initial implementation covered all three tasks (LangGraph ReAct Agent, Memory, MCP Server) with a well-organized modular architecture. The review identified **2 blocking issues (P0)**, **8 should-fix issues (P1)**, and **5 nice-to-have improvements (P2)**. All P0 and P1 issues have been resolved.

**Estimated Score: ~95–100 / 100** (after fixes, with Bonus B)

---

## Assignment Compliance

### Task 1: LangGraph ReAct Agent (50 pts)

| Requirement | Points | Status | Implementation |
|---|---|---|---|
| Query Router (structured/unstructured/out-of-scope) | 15 | ✅ Met | `agent/router.py` — LLM-based classification |
| Tools with Pydantic schemas | 15 | ✅ Met | 9 tools in `tools/structured_tools.py`, schemas in `tools/schemas.py` |
| Multi-step reasoning | 10 | ✅ Met | ReAct loop in `agent/graph.py` supports tool chaining |
| CLI with reasoning output | 5 | ✅ Met | `main.py` displays 🔧 Tool, 📊 Result, 💭 Thinking, 🤖 Agent |
| Max iterations fallback | 5 | ✅ Met | 12-iteration cap in `config.py`, enforced in `agent/graph.py` |

### Task 2: Memory (30 pts)

| Requirement | Points | Status | Implementation |
|---|---|---|---|
| Conversation Memory (SqliteSaver) | 10 | ✅ Met | `memory/checkpointer.py` — SqliteSaver with SQLite persistence |
| `--session` CLI arg | 5 | ✅ Met | `main.py` accepts `--session` for thread isolation |
| Survive restarts | 5 | ✅ Met | SQLite file persists on disk at `data/agent.db` |
| User Profile persistence | 5 | ✅ Met | `memory/user_profile.py` — per-user fact storage in SQLite |
| "What do you remember about me?" | 5 | ✅ Met | Profile facts injected into agent system prompt |

### Task 3: FastMCP Server (20 pts)

| Requirement | Points | Status | Implementation |
|---|---|---|---|
| FastMCP server | 10 | ✅ Met | `mcp/server.py` — FastMCP instance |
| ≥3 tools exposed | 5 | ✅ Met | 8 tools exposed via MCP |
| README instructions | 5 | ✅ Met | README includes start command and Claude Desktop config |

### General Requirements

| Requirement | Status | Implementation |
|---|---|---|
| Nebius Token Factory models | ✅ Met | `meta-llama/Meta-Llama-3.1-70B-Instruct` via Nebius API |
| `requirements.txt` with versions | ✅ Met | 10 dependencies with version constraints |
| README with setup/usage/architecture | ✅ Met | Comprehensive README with all sections |
| Type hints | ✅ Met | Consistent throughout all modules |
| Docstrings | ✅ Met | All public functions and classes documented |
| Design decisions documented | ✅ Met | Added to README after review |

---

## Issues Found and Fixes Applied

### 🔴 P0 — Blocking Issues (Fixed)

| # | File | Issue | Fix |
|---|---|---|---|
| 1 | `requirements.txt` | Missing `pydantic-settings` package — `config.py` imports `from pydantic_settings import BaseSettings` which is a separate package from `pydantic` since v2. Would cause `ImportError` on clean install. | Added `pydantic-settings>=2.0.0` to requirements |
| 2 | `requirements.txt` | Missing `langgraph-checkpoint-sqlite` package — `memory/checkpointer.py` imports `from langgraph.checkpoint.sqlite import SqliteSaver` which is a separate package in `langgraph>=0.4`. Would cause `ImportError`. | Added `langgraph-checkpoint-sqlite>=2.0.0` to requirements |

### 🟡 P1 — Should Fix Issues (Fixed)

| # | File | Issue | Fix |
|---|---|---|---|
| 3 | `requirements.txt` | Unused `aiosqlite>=0.20.0` dependency — code uses synchronous `sqlite3`, not async. | Removed from requirements |
| 4 | `tools/structured_tools.py` | Missing `import pandas as pd` — `_format_rows()` used `pd.DataFrame` type annotation with `# noqa: F821` suppression. | Added proper `import pandas as pd` |
| 5 | `main.py` | `print_reasoning_steps()` used `elif msg.content` which skipped content when tool_calls were present. LLMs sometimes include both. | Changed to show `💭 Thinking:` content alongside tool calls |
| 6 | `memory/checkpointer.py`, `memory/user_profile.py` | Manual path computation (`Path(__file__).parent.parent / settings.database_path`) duplicated logic from `config.py`'s `resolved_database_path` property. | Replaced with `settings.resolved_database_path` |
| 7 | `README.md` | Missing "Design Decisions" section — rubric awards points for explaining design choices. | Added section covering ReAct pattern, string returns, profile extraction, LLM routing, SQLite, pandas |
| 8 | `agent/nodes.py` | `llm.bind_tools(tools)` called on every agent node invocation instead of once. | Moved binding into `get_agent_node()` closure |
| 9 | `agent/profile_extractor.py` | Bare `except Exception: pass` silently swallowed all errors. | Added `logging.debug()` for traceability |
| 10 | `ARCHITECTURE.md` | Stale file references (`tools/registry.py`, `tools/structured.py`, `tools/unstructured.py`) that don't exist in actual code. | Updated to match actual file structure |

### 🟢 P2 — Nice to Have (Not Applied)

| # | File | Suggestion |
|---|---|---|
| 11 | `tools/schemas.py` | Add `Field(le=20)` to `GetSampleRowsInput.n` for Pydantic-level max enforcement |
| 12 | `tools/__init__.py` | Type `get_all_tools()` return as `list[BaseTool]` instead of `list` |
| 13 | `data/loader.py` | Add network error handling for HuggingFace download failures |
| 14 | `agent/router.py` | Use `with_structured_output()` for more reliable classification parsing |
| 15 | `data/loader.py` | Add `.copy()` or warning about `lru_cache` returning mutable DataFrame |

---

## Architecture Assessment

### Strengths
- **Clean modular structure** — 5 packages with clear separation of concerns
- **Proper LangGraph usage** — StateGraph with router, agent, tools, and fallback nodes
- **Comprehensive tool set** — 9 tools covering filtering, counting, distribution, search, and schema
- **Dual persistence** — Both conversation checkpoints and user profiles survive restarts
- **Good error handling** — Tools return error strings instead of raising exceptions
- **Transparent reasoning** — CLI shows all tool calls and results

### Areas for Improvement
- **LLM call efficiency** — 3 LLM calls minimum per user message (profile extraction + routing + agent). Could combine profile extraction with routing.
- **Router robustness** — String-based parsing of LLM classification output is brittle. Structured output would be more reliable.
- **Fallback quality** — Fallback message is generic; could summarize findings from previous tool calls.
- **Token management** — No explicit conversation history trimming or token counting for long sessions.

---

## Security Assessment

| Area | Status |
|---|---|
| API key handling | ✅ Loaded from `.env`, not hardcoded |
| SQL injection | ✅ Parameterized queries in `user_profile.py` |
| Input validation | ✅ Pydantic schemas validate tool inputs |
| Path traversal | ✅ No user-controlled file paths |
| Prompt injection | ⚠️ Standard LLM risk — user input passed directly to prompts |

---

## Files Reviewed

| File | Lines | Status |
|---|---|---|
| `config.py` | ~65 | ✅ Clean after fixes |
| `data/loader.py` | ~55 | ✅ Clean |
| `tools/schemas.py` | ~100 | ✅ Clean |
| `tools/structured_tools.py` | ~280 | ✅ Clean after fixes |
| `tools/__init__.py` | ~30 | ✅ Clean |
| `agent/state.py` | ~15 | ✅ Clean |
| `agent/router.py` | ~60 | ✅ Clean |
| `agent/nodes.py` | ~100 | ✅ Clean after fixes |
| `agent/graph.py` | ~65 | ✅ Clean |
| `agent/profile_extractor.py` | ~55 | ✅ Clean after fixes |
| `memory/checkpointer.py` | ~25 | ✅ Clean after fixes |
| `memory/user_profile.py` | ~65 | ✅ Clean after fixes |
| `main.py` | ~120 | ✅ Clean after fixes |
| `mcp/server.py` | ~85 | ✅ Clean |
| `requirements.txt` | ~10 | ✅ Clean after fixes |
| `README.md` | ~300 | ✅ Clean after fixes |
| `ARCHITECTURE.md` | ~200 | ✅ Clean after fixes |

---

## Bonus B — Query Recommender (Added Post-Review)

### Implementation
- Created [`tools/recommender.py`](tools/recommender.py) with `recommend_query` tool
- Updated [`agent/nodes.py`](agent/nodes.py) system prompt with recommendation flow rules
- Updated [`agent/router.py`](agent/router.py) to classify recommendation requests as "structured"
- Updated [`main.py`](main.py) with `recommend`/`suggest`/`what next` shortcut commands
- Updated [`tools/__init__.py`](tools/__init__.py) to include the new tool (now 10 tools total)

### Compliance
| Requirement | Status |
|---|---|
| "What should I query next?" triggers recommendation | ✅ Met |
| Uses conversation history and user profile | ✅ Met |
| Suggests but does NOT auto-execute | ✅ Met |
| User can refine suggestion through conversation | ✅ Met |
| Executes only after user confirms | ✅ Met |

**Updated Estimated Score: ~95–100 / 100** (with Bonus B)

---

## Conclusion

All blocking and should-fix issues have been resolved. The implementation fully covers the assignment requirements across all three tasks, plus the Bonus B query recommender feature. The codebase follows Python best practices with consistent type hints, docstrings, and error handling. The architecture is sound with clean separation of concerns and proper use of LangGraph, LangChain, and FastMCP. The query recommender adds an interactive "what should I query next?" capability with a confirm-before-execute flow, leveraging conversation history and user profiles for context-aware suggestions.
