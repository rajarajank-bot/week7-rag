import hashlib
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
DOCS_DIR.mkdir(exist_ok=True)
STORE_FILE = Path("vector_store.json")
MODEL = SentenceTransformer("all-MiniLM-L6-v2")

# Create 8 company policy documents (including outdated 2023 doc for Task 2 metadata filtering)
POLICY_DOCS = {
    "leave_policy.pdf.txt": ("HR", 2025, 1, "Employees get 12 casual leaves per year and 10 sick leaves per year. Maternity leave is 26 weeks."),
    "leave_policy_2023.pdf.txt": ("HR", 2023, 1, "OUTDATED: Employees get 8 casual leaves per year and 7 sick leaves per year."),
    "wfh_policy.pdf.txt": ("HR", 2025, 2, "Employees can work from home up to 2 days per week. WFH internet reimbursement is Rs. 1,000 per month."),
    "expense_policy.pdf.txt": ("Finance", 2025, 3, "Metro hotel limit is Rs. 4,500 per night. Non-metro hotel limit is Rs. 3,000 per night. Daily meal allowance is Rs. 600."),
    "it_security.pdf.txt": ("IT", 2025, 4, "Passwords must be at least 12 characters with 2FA enabled. Lost laptops must be reported within 24 hours."),
    "onboarding_guide.pdf.txt": ("HR", 2025, 5, "New joiners undergo a 6-month probation period. Compliance training must be completed within 14 days of joining."),
    "travel_policy.pdf.txt": ("Finance", 2025, 6, "Domestic economy flights must be booked 7 days in advance. Cab reimbursement requires a valid GST receipt."),
    "code_of_conduct.pdf.txt": ("Legal", 2025, 7, "All employees must protect confidential company data and disclose any conflicts of interest immediately."),
}

for fname, (_, _, _, content) in POLICY_DOCS.items():
    p = DOCS_DIR / fname
    if not p.exists():
        p.write_text(content, encoding="utf-8")

def load_and_index():
    existing = json.loads(STORE_FILE.read_text(encoding="utf-8")) if STORE_FILE.exists() else {"hashes": {}, "chunks": []}
    added, skipped = 0, 0
    chunks = list(existing["chunks"])
    hashes = dict(existing["hashes"])
    for fname, (dept, year, page, _) in POLICY_DOCS.items():
        raw = (DOCS_DIR / fname).read_text(encoding="utf-8")
        h = hashlib.sha256(raw.encode()).hexdigest()[:12]
        if hashes.get(fname) == h:
            skipped += 1
            continue
        hashes[fname] = h
        chunks.append({
            "id": f"{fname}_p{page}_c1",
            "file": fname.replace(".txt", ""),
            "dept": dept,
            "year": year,
            "page": page,
            "text": raw,
        })
        added += 1
    STORE_FILE.write_text(json.dumps({"hashes": hashes, "chunks": chunks}), encoding="utf-8")
    return len(POLICY_DOCS), len(chunks), added, skipped

print("=== TASK 1: INDEXING PIPELINE (IDEMPOTENCY) ===")
print("Run 1 -> files: %d | chunks: %d | indexed: %d | skipped: %d" % load_and_index())
print("Run 2 -> files: %d | chunks: %d | indexed: %d | skipped: %d (Idempotent!)" % load_and_index())

data = json.loads(STORE_FILE.read_text(encoding="utf-8"))["chunks"]
embs = MODEL.encode([c["text"] for c in data], normalize_embeddings=True)

def fit_context(chunks, budget=60):
    used, selected = 0, []
    for c in chunks:
        toks = len(c["text"].split())
        if used + toks <= budget:
            selected.append(c)
            used += toks
    return selected, used

def answer(question, k=4, threshold=0.30, budget=80):
    qv = MODEL.encode(question, normalize_embeddings=True)
    scores = embs @ qv
    order = np.argsort(-scores)[:k]
    top_score = float(scores[order[0]])
    if top_score < threshold:
        return "I don't have information on that.", top_score, 0
    cand = [data[i] for i in order]
    fitted, toks = fit_context(cand, budget=budget)
    best = fitted[0]["text"] if fitted else cand[0]["text"]
    return best, top_score, toks

print("\n=== CONTEXT BUDGET TEST (k = 2, 5, 10) ===")
for k_val in (2, 5, 10):
    _, sc, toks = answer("casual leaves per year", k=k_val, budget=60)
    print(f"k={k_val:<2} | tokens used: {toks}/60 | top_score: {sc:.2f}")

print("\n=== TASK 1: 6 ANSWERABLE + 4 UNANSWERABLE TESTS ===")
tests = [
    "How many casual leaves per year?",
    "How many sick leaves per year?",
    "What is WFH internet reimbursement?",
    "What is the metro hotel limit?",
    "What is the password minimum length?",
    "What is the probation period?",
    "Who won the world cup?",
    "What is the capital of Mars?",
    "What is Tesla stock price today?",
    "Who is the prime minister of Atlantis?",
]
for q in tests:
    ans, sc, _ = answer(q, k=4)
    tag = "ANSWERED" if sc >= 0.30 else "FALLBACK"
    print(f"[{tag}] Q: {q} -> {ans[:65]}")
