import json
import re
from groq import Groq

SYSTEM_PROMPT = """You are a helpful assistant answering questions about books using ONLY the provided CSV rows.

Rules:
- Do NOT invent any books or fields.
- Use ONLY the rows provided in the input.
- If the answer is not supported by the rows, say that clearly.
- Output MUST be valid JSON with exactly two keys:
  1) response: string
  2) metadata: array of row objects (only rows you referenced)
No markdown. No code fences. No extra keys.
"""

MODEL_FALLBACKS = [
    "llama-3.3-70b-versatile",
    "mixtral-8x7b-32768",
    "llama-3.2-3b-preview",
]

def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _try_models(client: Groq, messages, temperature: float):
    last_err = None
    for model in MODEL_FALLBACKS:
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
        except Exception as e:
            last_err = e
            continue
    raise last_err

def answer_with_groq(question: str, candidate_rows: list, api_key: str) -> dict:
    try:
        client = Groq(api_key=api_key)

        payload = {"question": question, "rows": candidate_rows}
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
        ]

        completion = _try_models(client, messages, temperature=0.2)

        content = completion.choices[0].message.content or ""
        content = _strip_code_fences(content)

        data = json.loads(content)

        if not isinstance(data, dict) or "response" not in data or "metadata" not in data:
            return {"response": "LLM returned invalid format.", "metadata": []}
        if not isinstance(data["metadata"], list):
            data["metadata"] = []
        if not isinstance(data["response"], str):
            data["response"] = str(data["response"])

        return data

    except Exception as e:
        return {
            "response": f"Groq/LLM error: {type(e).__name__}: {str(e)}",
            "metadata": []
        }
