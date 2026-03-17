"""
langgraph_agent.py — Example: LangGraph-based Agent
=====================================================
This is an example of a more complex agent built with LangGraph.
It uses a StateGraph with two nodes: a Reasoner and a Tool Executor.

Copy this to ../agent.py and let AutoResearch optimize it.

This agent deliberately scores ~55% on the default benchmark —
it has the right architecture but poor prompting and missing tools.
The Meta-Agent's job is to improve it overnight.

CONTRACT: Must export: def run_agent(query: str) -> str
"""

import os
import json
import math
from typing import TypedDict, Annotated

from openai import OpenAI

# ── Try to import LangGraph, fall back to a simple loop if not installed ──
try:
    from langgraph.graph import StateGraph, END
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False


# ─────────────────────────────────────────────────────────
# State Schema
# ─────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    messages: list[dict]
    tool_results: list[str]
    step_count: int
    final_answer: str | None


# ─────────────────────────────────────────────────────────
# System Prompt (Meta-Agent will improve this)
# ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful AI assistant. You can use tools to answer questions.
When you need to run a calculation, use the calculator tool.
When you need to look something up, use the web_search tool.
Always give a concise, direct answer."""


# ─────────────────────────────────────────────────────────
# Tools
# ─────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression. Input must be a valid Python math expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A valid math expression, e.g. '2 ** 10' or 'math.sqrt(256)'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for real-world information like weather, facts, or news.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string"
                    }
                },
                "required": ["query"]
            }
        }
    }
]


def _run_tool(name: str, args: dict) -> str:
    """Execute a tool call and return the string result."""
    if name == "calculator":
        expr = args.get("expression", "")
        try:
            # Safe eval: only allow math expressions
            safe_globals = {"__builtins__": {}, "math": math}
            result = eval(expr, safe_globals)  # noqa: S307
            return str(result)
        except Exception as e:
            return f"Calculator error: {e}"

    elif name == "web_search":
        q = args.get("query", "")
        # Simulated — real implementation would call an API
        return f"[Simulated web search for: '{q}'] Summary: This is a placeholder result. The actual answer may vary."

    return f"Unknown tool: {name}"


# ─────────────────────────────────────────────────────────
# LangGraph Nodes
# ─────────────────────────────────────────────────────────

def _make_llm_client() -> OpenAI:
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def reasoner_node(state: AgentState) -> AgentState:
    """Call the LLM to reason and optionally request a tool."""
    client = _make_llm_client()

    messages = state["messages"]
    if not messages or messages[0].get("role") != "system":
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=512,
        )
        msg = response.choices[0].message

        # Serialize for state storage
        msg_dict = {"role": "assistant", "content": msg.content or ""}

        if msg.tool_calls:
            # Store tool call info so tool_node can execute it
            tc = msg.tool_calls[0]
            msg_dict["tool_calls"] = [{
                "id": tc.id,
                "function": {"name": tc.function.name, "arguments": tc.function.arguments}
            }]
            # Store the original message object for API continuity
            state["messages"].append(msg)  # type: ignore[arg-type]
        else:
            state["messages"].append(msg_dict)
            state["final_answer"] = msg.content.strip() if msg.content else "No answer generated."

    except Exception as e:
        state["final_answer"] = f"Error: {e}"

    state["step_count"] = state.get("step_count", 0) + 1
    return state


def tool_node(state: AgentState) -> AgentState:
    """Execute the pending tool call and append the result."""
    last_msg = state["messages"][-1]

    # Handle both dict and SDK object forms
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        tc = last_msg.tool_calls[0]
        tool_name = tc.function.name
        tool_args = json.loads(tc.function.arguments)
        tool_call_id = tc.id
    elif isinstance(last_msg, dict) and last_msg.get("tool_calls"):
        tc = last_msg["tool_calls"][0]
        tool_name = tc["function"]["name"]
        tool_args = json.loads(tc["function"]["arguments"])
        tool_call_id = tc["id"]
    else:
        state["final_answer"] = "Error: tool_node reached without a pending tool call."
        return state

    result = _run_tool(tool_name, tool_args)
    state["tool_results"].append(result)

    state["messages"].append({
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": result,
    })
    return state


def should_continue(state: AgentState) -> str:
    """Router: decide whether to run a tool or end."""
    if state.get("final_answer") is not None:
        return "end"
    if state["step_count"] >= 8:  # Hard limit to avoid loops
        state["final_answer"] = state["messages"][-1].get("content", "I could not complete the task.")
        return "end"

    last_msg = state["messages"][-1]
    has_tool_call = (
        (hasattr(last_msg, "tool_calls") and last_msg.tool_calls) or
        (isinstance(last_msg, dict) and last_msg.get("tool_calls"))
    )
    return "tool" if has_tool_call else "end"


# ─────────────────────────────────────────────────────────
# Graph Construction
# ─────────────────────────────────────────────────────────

def _build_graph():
    """Compile the LangGraph StateGraph."""
    builder = StateGraph(AgentState)
    builder.add_node("reasoner", reasoner_node)
    builder.add_node("tool", tool_node)
    builder.set_entry_point("reasoner")
    builder.add_conditional_edges(
        "reasoner",
        should_continue,
        {"tool": "tool", "end": END},
    )
    builder.add_edge("tool", "reasoner")
    return builder.compile()


# Build once at import time (if LangGraph is available)
_graph = _build_graph() if HAS_LANGGRAPH else None


# ─────────────────────────────────────────────────────────
# Fallback: Plain loop (used when LangGraph not installed)
# ─────────────────────────────────────────────────────────

def _run_plain_loop(query: str) -> str:
    """Simple multi-turn loop used as a fallback."""
    client = _make_llm_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    for _ in range(8):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=512,
            )
            msg = resp.choices[0].message
            if msg.tool_calls:
                tc = msg.tool_calls[0]
                result = _run_tool(tc.function.name, json.loads(tc.function.arguments))
                messages.append(msg)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            else:
                return msg.content.strip() if msg.content else "No answer."
        except Exception as e:
            return f"Error: {e}"
    return "I could not complete the task within the step limit."


# ─────────────────────────────────────────────────────────
# Public Interface
# ─────────────────────────────────────────────────────────

def run_agent(query: str) -> str:
    """
    Main entry point. The AutoResearch evaluation engine calls this.

    Args:
        query: The user's question or instruction.
    Returns:
        The agent's final string answer.
    """
    if not query or not query.strip():
        return "Please provide a valid query."

    if _graph is not None:
        # Run via LangGraph
        initial_state: AgentState = {
            "query": query,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            "tool_results": [],
            "step_count": 0,
            "final_answer": None,
        }
        try:
            final_state = _graph.invoke(initial_state)
            return final_state.get("final_answer") or "No answer produced."
        except Exception as e:
            return f"Error during graph execution: {e}"
    else:
        # Fallback to plain loop
        return _run_plain_loop(query)


if __name__ == "__main__":
    test_queries = [
        "What is 2 to the power of 10?",
        "If it takes 5 machines 5 minutes to make 5 widgets, how long for 100 machines to make 100 widgets?",
        "Search for the weather in Tokyo today.",
    ]
    for q in test_queries:
        print(f"Q: {q}")
        print(f"A: {run_agent(q)}")
        print()
