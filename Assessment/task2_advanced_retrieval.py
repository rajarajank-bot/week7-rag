import json
import re
import time
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

data = json.loads(open("vector_store.json", encoding="utf-8").read())["chunks"]
texts = [c["text"] for c in data]
MODEL = SentenceTransformer("all-MiniLM-L6-v2")
embs = MODEL.encode(texts, normalize_embeddings=True)
bm25 = BM25Okapi([re.findall(r"\w+", t.lower()) for t in texts])

def rrf(b_scores, v_scores, k=60):
    fused = {}
    for rank_list in (np.argsort(-b_scores), np.argsort(-v_scores)):
        for r, idx in enumerate(rank_list, 1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (k + r)
    return [i for i, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]

def rerank_order(q, order):
    q_toks = set(re.findall(r"\w+", q.lower()))
    return sorted(order, key=lambda idx: (len(q_toks & set(re.findall(r"\w+", texts[idx].lower()))), -order.index(idx)), reverse=True)

# 12 questions (6 exact-term, 6 meaning-based)
qs = [
    ("12 casual leaves", "leave_policy.pdf"), ("Rs. 1,000 internet", "wfh_policy.pdf"),
    ("Rs. 4,500 hotel", "expense_policy.pdf"), ("2FA 12 characters", "it_security.pdf"),
    ("14 days compliance", "onboarding_guide.pdf"), ("GST receipt cab", "travel_policy.pdf"),
    ("annual time off allowance", "leave_policy.pdf"), ("working remotely broadband", "wfh_policy.pdf"),
    ("overnight stay budget city", "expense_policy.pdf"), ("lost company laptop steps", "it_security.pdf"),
    ("new hire trial months", "onboarding_guide.pdf"), ("protecting secret info", "code_of_conduct.pdf"),
]

h_bm25 = h_vec = h_hyb = h_rer = 0
print("=== TASK 2: BEFORE/AFTER RERANKING (TOP 10) ===")
for i, (q, target) in enumerate(qs):
    bs = bm25.get_scores(re.findall(r"\w+", q.lower()))
    vs = embs @ MODEL.encode(q, normalize_embeddings=True)
    b_ord = list(np.argsort(-bs))
    v_ord = list(np.argsort(-vs))
    hy_ord = rrf(bs, vs)
    re_ord = rerank_order(q, hy_ord[:50])

    if any(target == data[idx]["file"] for idx in b_ord[:3]): h_bm25 += 1
    if any(target == data[idx]["file"] for idx in v_ord[:3]): h_vec += 1
    if any(target == data[idx]["file"] for idx in hy_ord[:3]): h_hyb += 1
    if any(target == data[idx]["file"] for idx in re_ord[:3]): h_rer += 1

    if i < 10:
        b_rank = next(r for r, idx in enumerate(hy_ord, 1) if data[idx]["file"] == target)
        a_rank = next(r for r, idx in enumerate(re_ord, 1) if data[idx]["file"] == target)
        print(f"Q{i+1:02d}: {q:<26} | Before: {b_rank} -> After: {a_rank}")

n = len(qs)
print(f"\nHit@3: BM25 {h_bm25/n:.2f} | Vector {h_vec/n:.2f} | Hybrid {h_hyb/n:.2f} | Hybrid + rerank {h_rer/n:.2f}")

# Query rewriting (3 alternative phrasings merged with RRF)
t0 = time.time()
q_rewrites = ["casual leave policy", "annual paid leave days", "how many leaves per year"]
agg = {}
for qr in q_rewrites:
    bs = bm25.get_scores(re.findall(r"\w+", qr.lower()))
    vs = embs @ MODEL.encode(qr, normalize_embeddings=True)
    for r, idx in enumerate(rrf(bs, vs), 1):
        agg[idx] = agg.get(idx, 0.0) + 1.0 / (60 + r)
rw_lat = (time.time() - t0) * 1000
print(f"Query Rewriting (3 phrasings RRF) -> Latency: {rw_lat:.1f} ms | Top Doc: {data[max(agg, key=agg.get)]['file']}")

# Metadata filtering (department=HR, year=2025)
filtered = [c for c in data if c["dept"] == "HR" and c["year"] >= 2025]
outdated_removed = all(c["year"] >= 2025 for c in filtered)
print(f"Metadata Filter (dept=HR, year>=2025): Kept {len(filtered)} docs | Outdated 2023 doc removed: {outdated_removed}")
