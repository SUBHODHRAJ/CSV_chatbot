import json
import re
from groq import Groq

ROUTER_SYSTEM = """You convert a user's natural language question about a books CSV into a JSON plan.

Return ONLY valid JSON (no markdown). Schema:

{
  "intent": "list|top|count|avg|min|max|search",
  "filters": [
    {"field": "title|author|publisher|language|genre|year|any", "op": "contains|eq|gt|gte|lt|lte|between", "value": "string_or_number_or_list"}
  ],
  "sort": {"field": "rating|ratings_count|price|pages|year|any", "order": "asc|desc"} | null,
  "limit": 1-50
}

Rules:
- If the user asks for "top/best", intent should be "top" and order "desc".
- If they ask "how many", use intent "count".
- If they ask "average", use intent "avg" and field "rating" if relevant.
- Use "year" filter when user mentions years.
- If field is unclear, use field "any".
- limit default 10, top default 5.
"""

def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()

MODEL_FALLBACKS = [
    "llama-3.3-70b-versatile",
    "mixtral-8x7b-32768",
    "llama-3.2-3b-preview",
]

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

def build_plan(question: str, api_key: str) -> dict:
    client = Groq(api_key=api_key)
    messages = [
        {"role": "system", "content": ROUTER_SYSTEM},
        {"role": "user", "content": question}
    ]
    comp = _try_models(client, messages, temperature=0.0)
    content = _strip_code_fences(comp.choices[0].message.content or "")
    plan = json.loads(content)

    # minimal defaults/safety
    if "intent" not in plan:
        plan["intent"] = "search"
    plan.setdefault("filters", [])
    plan.setdefault("sort", None)
    plan.setdefault("limit", 10)
    try:
        plan["limit"] = int(plan["limit"])
    except:
        plan["limit"] = 10
    plan["limit"] = max(1, min(50, plan["limit"]))

    return plan
