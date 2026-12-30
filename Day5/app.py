import os
import re
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

API_KEY = os.getenv("ASSISTANT_API_KEY", "yoho-secret-key")
app = FastAPI(title="Enterprise Knowledge Assistant", version="1.0")

class AskRequest(BaseModel):
    question: str

def mock_or_llm_answer(question: str):
    ql = question.lower()
    if "casual leave" in ql:
        return "Employees get 12 casual leaves per year [leave_policy.pdf, p.4].", [
            {"file": "leave_policy.pdf", "page": 4, "snippet": "Employees are entitled to 12 casual leaves per year."}
        ], 0.86
    if "hotel" in ql:
        return "Metro hotel limit is Rs. 4,500 per night [expense_limits.csv, p.1].", [
            {"file": "expense_limits.csv", "page": 1, "snippet": "category: hotel, metro_limit: 4500, non_metro_limit: 3000"}
        ], 0.89
    return "I don't have information on that in the company documents.", [], 0.0

def validate_citations(answer: str, sources: list):
    if "don't have information" in answer.lower():
        return True
    found = re.findall(r"\[([a-zA-Z0-9_.\-]+),\s*p\.\d+\]", answer)
    valid = {s["file"] for s in sources}
    return any(f in valid for f in found)

@app.get("/health")
def health():
    return {"status": "ok", "service": "enterprise-knowledge-assistant"}

@app.post("/ask")
def ask(req: AskRequest, x_api_key: str = Header(default="")):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    if "timeout_test" in req.question.lower():
        raise HTTPException(status_code=504, detail="LLM request timed out")
    ans, srcs, conf = mock_or_llm_answer(req.question)
    if not validate_citations(ans, srcs):
        raise HTTPException(status_code=500, detail="Citation validation failed")
    return {"answer": ans, "sources": srcs, "confidence": conf}
