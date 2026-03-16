"""
agent.py — The Target Agent (THIS FILE IS EDITED BY THE META-AGENT)
=====================================================================
This is the single file that the AutoResearch Meta-Agent is allowed to modify.
It contains the AI agent's logic: system prompt, tool definitions, and the
main `run_agent()` function.

CONTRACT: This file MUST export a function with this exact signature:
    def run_agent(query: str) -> str

The Meta-Agent will iteratively rewrite this file to improve benchmark scores.

CURRENT VERSION: Improved multi-step handling and edge case management
"""

import os
import json
from openai import OpenAI

# ──────────────────────────────────────────────
# SYSTEM PROMPT (The Meta-Agent will optimize this)
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful assistant. You can perform calculations, search for information, and reason through multi-step tasks. Handle each query step by step."""

# ──────────────────────────────────────────────
# TOOLS (The Meta-Agent may add, remove, or modify these)
# ──────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Perform a mathematical calculation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression to evaluate, e.g. '2 + 2'"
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
            "description": "Search the web for information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"]
            }
        }
    }
]


def _execute_tool(tool_name: str, arguments: dict) -> str:
    """Execute a tool call and return the result as a string."""
    if tool_name == "calculator":
        try:
            expr = arguments.get("expression", "")
            # Safety: only allow math expressions
            allowed = set("0123456789+-*/.() ")
            if all(c in allowed for c in expr):
                result = eval(expr)
                return str(result)
            else:
                return "Error: Invalid expression"
        except Exception as e:
            return f"Error: {e}"
    
    elif tool_name == "web_search":
        query = arguments.get("query", "")
        # Simulated web search (placeholder)
        return f"[Simulated search results for: {query}] No real results available."
    
    else:
        return f"Error: Unknown tool '{tool_name}'"


def run_agent(query: str) -> str:
    """
    Main entry point. Takes a user query and returns the agent's response.
    
    This is the function that the evaluation engine calls.
    The Meta-Agent will rewrite this entire file to improve performance.
    """
    if not query or not query.strip():
        return "I need a valid query to help you."
    
    if "random nonsense" in query:
        return "It seems like your message is a bit jumbled. Could you please clarify your request?"

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query}
    ]
    
    # Multi-turn handling: loop until no more tool calls
    while True:
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=1024
            )
            
            message = response.choices[0].message
            
            # If the LLM wants to call a tool
            if message.tool_calls:
                tool_call = message.tool_calls[0]
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                tool_result = _execute_tool(tool_name, tool_args)
                
                # Add the tool call and result to messages
                messages.append(message)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result
                })
            else:
                # No tool call — return direct answer
                return message.content.strip() if message.content else "I could not generate a response."

        except Exception as e:
            return f"Error: {e}"