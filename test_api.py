import os
from openai import OpenAI

key = os.environ.get("OPENAI_API_KEY")
print(f"Key preview: {key[:10]}...{key[-5:] if key else 'None'}")
print(f"Key length: {len(key) if key else 0}")

client = OpenAI(api_key=key)

try:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=5
    )
    print("Success:", response.choices[0].message.content)
except Exception as e:
    print("Failure:", e)
