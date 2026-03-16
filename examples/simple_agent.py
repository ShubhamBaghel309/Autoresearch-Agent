"""
simple_agent.py — Example: Plain Python Agent (No Framework)
=============================================================
This is an example of a minimal agent using raw OpenAI API calls.
Copy this to ../agent.py and let AutoResearch optimize it.

This agent deliberately scores poorly (~40%) on the default benchmark
to demonstrate how the Meta-Agent can improve it overnight.
"""

import os
import json
from openai import OpenAI


SYSTEM_PROMPT = "You are a helpful assistant. Answer questions briefly."


def run_agent(query: str) -> str:
    """Simple single-turn agent with no tools. Scores ~40%."""
    if not query or not query.strip():
        return "Please provide a question."
    
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query}
            ],
            temperature=0.0,
            max_tokens=512
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    # Quick manual test
    test_queries = [
        "What is 15 + 27?",
        "Search for the weather in Tokyo today.",
        "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
    ]
    for q in test_queries:
        print(f"Q: {q}")
        print(f"A: {run_agent(q)}")
        print()
