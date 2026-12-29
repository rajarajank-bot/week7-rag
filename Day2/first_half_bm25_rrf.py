import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

COLLECTION_NAME = "week7_day1_rag"
MODEL_NAME = "all-MiniLM-L6-v2"

# Load chunks from docs/
def load_chunks(folder="docs", size=300, overlap=50):
    chunks = []
    for f in sorted(Path(folder).glob("*.txt")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        start = 0
        idx = 0
        while start < len(text):
            c = text[start:start+size].strip()
            if c:
                chunks.append({"id": f"{f.name}_c{idx}", "source": f.name, "text": c})
                idx += 1
            start += size - overlap
    return chunks

def tokenize(text):
    return re.findall(r"\w+", text.lower())

chunks = load_chunks()
corpus_tokens = [tokenize(c["text"]) for c in chunks]
bm25 = BM25Okapi(corpus_tokens)

embed_model = SentenceTransformer(MODEL_NAME)
qdrant = QdrantClient(path="./qdrant_local")

# 12 test questions: 6 exact terms + 6 meaning-based
test_questions = [
    # Exact terms
    ("12 casual leaves per year", "leave_policy.txt", "exact"),
    ("Rs. 1,000 internet reimbursement", "wfh_policy.txt", "exact"),
    ("2FA 12 characters password", "it_security_policy.txt", "exact"),
    ("Rs. 4,500 metro cities hotel", "expense_reimbursement.txt", "exact"),
    ("14 days compliance training", "onboarding_guide.txt", "exact"),
    ("26 weeks maternity leave", "leave_policy.txt", "exact"),
    # Meaning-based
    ("How many days off when sick?", "leave_policy.txt", "meaning"),
    ("Can I work remotely permanently?", "wfh_policy.txt", "meaning"),
    ("What to do if company laptop is stolen?", "it_security_policy.txt", "meaning"),
    ("Food budget during office trips?", "expense_reimbursement.txt", "meaning"),
    ("Who helps new joiners settle in?", "onboarding_guide.txt", "meaning"),
    ("Can unused annual off days roll over?", "leave_policy.txt", "meaning"),
]

def bm25_search(query, top_k=5):
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [chunks[i]["source"] for i, _ in ranked]

def vector_search(query, top_k=5):
    q_vec = embed_model.encode(query).tolist()
    res = qdrant.query_points(collection_name=COLLECTION_NAME, query=q_vec, limit=top_k).points
    return [r.payload["source"] for r in res]

def rrf(rankings, weights=None, k=60):
    if weights is None:
        weights = [1.0] * len(rankings)
    scores = {}
    for w, rank_list in zip(weights, rankings):
        for rank, doc_id in enumerate(rank_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w * (1.0 / (k + rank))
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

print("=== TASK 1: BM25 vs VECTOR SEARCH SIDE BY SIDE (Top-3) ===")
print(f"{'Question':<42} | {'Type':<7} | {'BM25 Hit':<8} | {'Vector Hit':<10}")
print("-" * 78)

bm25_hits, vec_hits = 0, 0
bm25_lists, vec_lists = [], []

for q, expected, qtype in test_questions:
    b_res = bm25_search(q, top_k=5)
    v_res = vector_search(q, top_k=5)
    bm25_lists.append(b_res)
    vec_lists.append(v_res)
    
    b_hit = expected in b_res[:3]
    v_hit = expected in v_res[:3]
    bm25_hits += int(b_hit)
    vec_hits += int(v_hit)
    print(f"{q:<42} | {qtype:<7} | {str(b_hit):<8} | {str(v_hit):<10}")

n = len(test_questions)
print(f"\nHit@3 Summary -> BM25: {bm25_hits/n:.2f} | Vector: {vec_hits/n:.2f}")

print("\n=== TASK 2: HYBRID SEARCH WITH RRF (Weight Tuning) ===")
for w_bm25 in [0.3, 0.5, 0.7]:
    w_vec = round(1.0 - w_bm25, 1)
    h_hits = 0
    for idx, (q, expected, _) in enumerate(test_questions):
        fused = rrf([bm25_lists[idx], vec_lists[idx]], weights=[w_bm25, w_vec], k=60)
        if expected in fused[:3]:
            h_hits += 1
    print(f"Weight (BM25={w_bm25}, Vector={w_vec}) -> Hybrid Hit@3: {h_hits/n:.2f}")

print("\nDefault Recommendation: Weight 0.5 (balanced) gives equal importance to exact keywords and semantic meaning.")
