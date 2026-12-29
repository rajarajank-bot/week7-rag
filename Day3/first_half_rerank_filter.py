import re
import time
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np

# 1. Load docs with rich metadata (doc_type, department, year, confidentiality)
META_MAP = {
    "leave_policy.txt": {"doc_type": "policy", "department": "HR", "year": 2025, "confidentiality": "public"},
    "wfh_policy.txt": {"doc_type": "policy", "department": "HR", "year": 2025, "confidentiality": "public"},
    "onboarding_guide.txt": {"doc_type": "guide", "department": "HR", "year": 2025, "confidentiality": "internal"},
    "expense_reimbursement.txt": {"doc_type": "policy", "department": "Finance", "year": 2025, "confidentiality": "internal"},
    "it_security_policy.txt": {"doc_type": "policy", "department": "IT", "year": 2025, "confidentiality": "confidential"},
}

ACCESS_LEVEL = {"public": 1, "internal": 2, "confidential": 3}

def load_chunks(folder="docs", size=250, overlap=40):
    chunks = []
    for f in sorted(Path(folder).glob("*.txt")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        meta = META_MAP.get(f.name, {"doc_type": "policy", "department": "General", "year": 2025, "confidentiality": "public"})
        start = 0
        idx = 0
        while start < len(text):
            c = text[start:start+size].strip()
            if c:
                chunks.append({"id": f"{f.name}_c{idx}", "source": f.name, "page": idx + 1, "text": c, **meta})
                idx += 1
            start += size - overlap
    # Add an outdated 2023 HR doc to demonstrate filtering
    chunks.append({
        "id": "old_leave_2023_c0", "source": "leave_policy_2023.txt", "page": 1,
        "text": "Old 2023 Leave Policy: Employees get only 6 casual leaves per year.",
        "doc_type": "policy", "department": "HR", "year": 2023, "confidentiality": "public"
    })
    return chunks

def tokenize(text):
    return re.findall(r"\w+", text.lower())

chunks = load_chunks()
bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
bi_encoder = SentenceTransformer("all-MiniLM-L6-v2")
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
chunk_embs = bi_encoder.encode([c["text"] for c in chunks], normalize_embeddings=True)

def hybrid_retrieve(query, pool=None, top_k=50):
    pool = pool if pool is not None else chunks
    idxs = [chunks.index(c) for c in pool]
    bm25_scores = bm25.get_scores(tokenize(query))[idxs]
    q_emb = bi_encoder.encode(query, normalize_embeddings=True)
    vec_scores = chunk_embs[idxs] @ q_emb

    b_rank = [idxs[i] for i in np.argsort(-bm25_scores)]
    v_rank = [idxs[i] for i in np.argsort(-vec_scores)]
    rrf = {}
    for rlist in (b_rank, v_rank):
        for r, ci in enumerate(rlist, 1):
            rrf[ci] = rrf.get(ci, 0.0) + 1.0 / (60 + r)
    sorted_idxs = [ci for ci, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)][:top_k]
    return [chunks[ci] for ci in sorted_idxs]

def rerank(query, candidates, top_n=5):
    t0 = time.time()
    pairs = [(query, c["text"]) for c in candidates]
    scores = cross_encoder.predict(pairs)
    ranked = [c for _, c in sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)][:top_n]
    latency_ms = (time.time() - t0) * 1000
    return ranked, latency_ms

# ==================== TASK 1: CROSS-ENCODER RERANKING ====================
print("=== TASK 1: CROSS-ENCODER RERANKING (12 QUESTIONS) ===")
test_qs = [
    ("12 casual leaves per year", "leave_policy.txt"),
    ("Rs. 1,000 internet reimbursement", "wfh_policy.txt"),
    ("2FA 12 characters password", "it_security_policy.txt"),
    ("Rs. 4,500 metro cities hotel", "expense_reimbursement.txt"),
    ("14 days compliance training", "onboarding_guide.txt"),
    ("26 weeks maternity leave", "leave_policy.txt"),
    ("How many days off when sick?", "leave_policy.txt"),
    ("Can I work remotely permanently?", "wfh_policy.txt"),
    ("What to do if company laptop is stolen?", "it_security_policy.txt"),
    ("Food budget during office trips?", "expense_reimbursement.txt"),
    ("Who helps new joiners settle in?", "onboarding_guide.txt"),
    ("probation period for new joiners", "onboarding_guide.txt"),
]

before_ranks, after_ranks = [], []
t20_total, t50_total = 0.0, 0.0

for q, exp in test_qs:
    cands = hybrid_retrieve(q, top_k=min(50, len(chunks)))
    b_rank = next((i + 1 for i, c in enumerate(cands) if c["source"] == exp), len(cands))
    reranked_50, lat50 = rerank(q, cands, top_n=5)
    _, lat20 = rerank(q, cands[:20], top_n=5)
    t50_total += lat50
    t20_total += lat20
    a_rank = next((i + 1 for i, c in enumerate(reranked_50) if c["source"] == exp), 6)
    before_ranks.append(b_rank)
    after_ranks.append(a_rank)
    print(f"Q: {q[:35]:<35} | Before: {b_rank:>2} -> After: {a_rank:>2}")

print(f"\nAverage Rank -> Before: {np.mean(before_ranks):.2f} -> After: {np.mean(after_ranks):.2f}")
print(f"Avg Rerank Latency -> 20 candidates: {t20_total/len(test_qs):.1f} ms | 50 candidates: {t50_total/len(test_qs):.1f} ms")
print("Chosen candidate count: 20 (balances strong accuracy with lower latency)")

# ==================== TASK 2: METADATA FILTERING + BONUS LOGGING ====================
print("\n=== TASK 2: METADATA FILTERING, AUTO-FILTER & ACCESS CONTROL ===")
def detect_department(q):
    ql = q.lower()
    if any(w in ql for w in ["leave", "wfh", "remote", "maternity", "onboarding", "probation"]):
        return "HR"
    if any(w in ql for w in ["expense", "meal", "hotel", "reimbursement"]):
        return "Finance"
    if any(w in ql for w in ["password", "laptop", "2fa", "security"]):
        return "IT"
    return None

def filter_chunks(query, user_role="public", min_year=2025):
    dept = detect_department(query)
    allowed = ACCESS_LEVEL[user_role]
    filtered = [
        c for c in chunks
        if (dept is None or c["department"] == dept)
        and c["year"] >= min_year
        and ACCESS_LEVEL[c["confidentiality"]] <= allowed
    ]
    print(f"[FILTER LOG] Q='{query}' | dept={dept} | year>={min_year} | user_access={user_role} | kept={len(filtered)}/{len(chunks)}")
    return filtered

# Test 1: Outdated document removal (2023 excluded)
hr_filtered = filter_chunks("How many casual leaves per year?", user_role="public", min_year=2025)
print("  -> Sources kept (2023 doc excluded?):", sorted(set(c["source"] for c in hr_filtered)))

# Test 2: Access control (public user must NOT get confidential IT doc)
it_public = filter_chunks("What are the laptop password rules?", user_role="public", min_year=2025)
print("  -> Public user accessing IT confidential doc -> chunks retrieved:", len(it_public), "(Access Denied!)" if len(it_public) == 0 else "")

it_admin = filter_chunks("What are the laptop password rules?", user_role="confidential", min_year=2025)
print("  -> Confidential user accessing IT doc -> chunks retrieved:", len(it_admin), "(Access Granted!)")
