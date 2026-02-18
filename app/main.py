import os
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from dotenv import load_dotenv
from .router_llm import build_plan
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse



from .schema import AskRequest, AskResponse
from .retrieval import CSVBookRetriever
from .llm import answer_with_groq

# Load .env from project root
load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")

CSV_PATH = os.getenv("CSV_PATH") or str(Path(__file__).resolve().parents[1] / "data" / "books.csv")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI(title="CSV Book Chatbot", version="0.1.0")

@app.exception_handler(Exception)
async def all_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"response": f"Server error: {type(exc).__name__}: {str(exc)}", "metadata": []}
    )
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")

if not os.path.exists(CSV_PATH):
    raise RuntimeError(f"CSV not found at: {CSV_PATH}")

retriever = CSVBookRetriever(CSV_PATH)

UI_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>CSV Book Chatbot</title>
  <style>
    body{font-family:Arial, sans-serif; max-width:900px; margin:40px auto; padding:0 16px;}
    textarea{width:100%; height:90px; font-size:16px; padding:10px;}
    button{padding:10px 18px; font-size:16px; cursor:pointer;}
    pre{background:#111; color:#eee; padding:14px; border-radius:8px; overflow:auto;}
    .row{display:flex; gap:12px; align-items:center;}
    .hint{color:#555; margin-top:8px;}
  </style>
</head>
<body>
  <h1>CSV Book Chatbot</h1>
  <div class="row">
    <button onclick="ask()">Ask</button>
    <span class="hint">Try: "Top 10 books by rating" | "Books after 2010" | "How many books in English"</span>
  </div>
  <textarea id="q" placeholder="Type your question..."></textarea>
  <h3>Response JSON</h3>
  <pre id="out">{}</pre>

<script>
async function ask(){
  const q = document.getElementById('q').value.trim();
  if(!q){ alert("Enter a question"); return; }
  document.getElementById('out').textContent = "Loading...";

  const res = await fetch('/ask', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({question:q})
  });

  const text = await res.text();

  try{
    const json = JSON.parse(text);
    document.getElementById('out').textContent = JSON.stringify(json, null, 2);
  }catch(e){
    document.getElementById('out').textContent = `HTTP ${res.status}\\n` + text;
  }
}
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def root_ui():
    return UI_HTML

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY missing in .env")

    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required")

    # 1) Build plan from natural language (LLM router)
    plan = build_plan(question, GROQ_API_KEY)

    # 2) Execute plan on CSV
    result = retriever.execute_plan(plan)

    # 3) If result is aggregation, answer directly
    if isinstance(result, dict) and result.get("_type") == "count":
        return {"response": f"There are {result['_count']} books matching your query.", "metadata": result["_sample"]}

    if isinstance(result, dict) and result.get("_type") in ("avg", "min", "max"):
        v = result["_value"]
        if v is None:
            return {"response": "Not enough numeric data to compute that for the selected books.", "metadata": result["_sample"]}
        label = result["_type"]
        return {"response": f"The {label} value for the matching books is {v:.2f}.", "metadata": result["_sample"]}

    # 4) Otherwise, ask the answer LLM to produce final response JSON
    rows = result if isinstance(result, list) else []
    return answer_with_groq(question, rows, GROQ_API_KEY)
