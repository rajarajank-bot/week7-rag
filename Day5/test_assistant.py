import numpy as np
from fastapi.testclient import TestClient
from app import app, API_KEY, validate_citations
from first_half_corpus_hybrid import rrf_fuse

client = TestClient(app)

# 1. Health endpoint
def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

# 2. Unauthorized without API key
def test_ask_unauthorized():
    r = client.post("/ask", json={"question": "casual leave?"})
    assert r.status_code == 401

# 3. Valid /ask with inline citation & sources
def test_ask_casual_leave():
    r = client.post("/ask", json={"question": "How many casual leaves?"}, headers={"X-API-Key": API_KEY})
    assert r.status_code == 200
    data = r.json()
    assert "[leave_policy.pdf, p.4]" in data["answer"]
    assert len(data["sources"]) == 1 and data["confidence"] == 0.86

# 4. Fallback for unknown question
def test_ask_fallback():
    r = client.post("/ask", json={"question": "What is Mars weather?"}, headers={"X-API-Key": API_KEY})
    assert r.status_code == 200
    assert "don't have information" in r.json()["answer"].lower()

# 5. Empty question validation error
def test_ask_empty():
    r = client.post("/ask", json={"question": "   "}, headers={"X-API-Key": API_KEY})
    assert r.status_code == 400

# 6. Timeout error handling
def test_ask_timeout():
    r = client.post("/ask", json={"question": "timeout_test"}, headers={"X-API-Key": API_KEY})
    assert r.status_code == 504

# Unit tests for RRF & citation validator
def test_rrf_fuse():
    res = rrf_fuse(np.array([0.1, 0.9, 0.2]), np.array([0.2, 0.8, 0.1]))
    assert res[0] == 1

def test_citation_validator():
    assert validate_citations("Fact [doc.pdf, p.1].", [{"file": "doc.pdf"}]) is True
    assert validate_citations("Fake [wrong.pdf, p.1].", [{"file": "doc.pdf"}]) is False
