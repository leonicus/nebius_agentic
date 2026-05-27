"""CLI entry point for the Customer Service Data Analyst Agent."""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for session and user configuration."""
    parser = argparse.ArgumentParser(
        description="Customer Service Data Analyst Agent"
    )
    parser.add_argument(
        "--session",
        type=str,
        default=None,
        help="Session ID for conversation persistence (default: auto-generated)",
    )
    parser.add_argument(
        "--user",
        type=str,
        default="default",
        help="User ID for profile persistence (default: 'default')",
    )
    return parser.parse_args()


def print_banner(session_id: str, user_id: str) -> None:
    """Print the welcome banner with session and user information."""
    print("\n" + "=" * 60)
    print("  🤖 Customer Service Data Analyst Agent")
    print("=" * 60)
    print(f"  Session: {session_id}")
    print(f"  User:    {user_id}")
    print("-" * 60)
    print("  Commands: 'quit' to exit, 'profile' to view profile,")
    print("            'clear' to start new session, 'recommend' for suggestions")
    print("=" * 60 + "\n")


def print_reasoning_steps(messages: list) -> None:
    """Print the reasoning steps from agent messages."""
    for i, msg in enumerate(messages):
        if isinstance(msg, AIMessage):
            # Print thinking/content if present alongside tool calls
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                if msg.content:
                    print(f"  💭 Thinking: {msg.content}")
                for tc in msg.tool_calls:
                    args_str = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                    print(f"  🔧 Tool: {tc['name']}({args_str})")
            elif msg.content:
                print(f"\n🤖 Agent: {msg.content}\n")
        elif isinstance(msg, ToolMessage):
            content = str(msg.content)
            if len(content) > 300:
                content = content[:300] + "..."
            print(f"  📊 Result: {content}")


def main() -> None:
    """Run the interactive CLI loop for the data analyst agent."""
    args = parse_args()
    session_id = args.session or str(uuid.uuid4())
    user_id = args.user

    print_banner(session_id, user_id)

    # Load dataset
    print("📂 Loading dataset...")
    from data.loader import get_dataframe

    df = get_dataframe()
    print(f"✅ Dataset loaded: {len(df)} rows\n")

    # Build graph
    print("🔨 Building agent graph...")
    from agent import build_graph, extract_and_store_profile
    from memory import get_profile_store

    graph = build_graph()
    print("✅ Agent ready!\n")

    config: dict = {"configurable": {"thread_id": session_id}}

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            # Handle special commands
            if user_input.lower() in ("quit", "exit", "q"):
                print("\n👋 Goodbye!")
                break

            if user_input.lower() == "profile":
                store = get_profile_store()
                print(f"\n{store.get_profile_summary(user_id)}\n")
                continue

            if user_input.lower() == "clear":
                session_id = str(uuid.uuid4())
                config = {"configurable": {"thread_id": session_id}}
                print(f"\n🔄 New session started: {session_id}\n")
                continue

            if user_input.lower() in ("recommend", "suggest", "what next"):
                # Shortcut: transform into a recommendation request
                user_input = "What should I query next?"

            # Extract profile facts (best-effort)
            extract_and_store_profile(user_id, user_input)

            # Invoke the agent graph
            print()  # blank line before reasoning
            result = graph.invoke(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "user_id": user_id,
                },
                config=config,
            )

            # Find new messages (after the user's input)
            all_messages = result.get("messages", [])
            # Find the index of the last HumanMessage matching our input
            start_idx = 0
            for i, msg in enumerate(all_messages):
                if isinstance(msg, HumanMessage) and msg.content == user_input:
                    start_idx = i + 1

            new_messages = all_messages[start_idx:]
            print_reasoning_steps(new_messages)

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
