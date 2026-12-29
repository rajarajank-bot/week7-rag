import os
import time
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

load_dotenv()
COLLECTION_NAME = "week7_day1_rag"
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"

embed_model = SentenceTransformer(MODEL_NAME)
qdrant = QdrantClient(path="./qdrant_local")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# 10 short / vague questions
vague_questions = [
    ("wfh rules?", "wfh_policy.txt"),
    ("sick leave?", "leave_policy.txt"),
    ("casual leaves?", "leave_policy.txt"),
    ("meal allowance?", "expense_reimbursement.txt"),
    ("hotel limit?", "expense_reimbursement.txt"),
    ("password rules?", "it_security_policy.txt"),
    ("lost laptop?", "it_security_policy.txt"),
    ("probation time?", "onboarding_guide.txt"),
    ("buddy system?", "onboarding_guide.txt"),
    ("maternity days?", "leave_policy.txt"),
]

def vec_search(text, top_k=5):
    q_vec = embed_model.encode(text).tolist()
    res = qdrant.query_points(collection_name=COLLECTION_NAME, query=q_vec, limit=top_k).points
    return [r.payload["source"] for r in res]

def rrf(rankings, k=60):
    scores = {}
    for rank_list in rankings:
        for rank, doc_id in enumerate(rank_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

def rewrite_query(query):
    prompt = f"Rewrite this short query into 3 clear alternative search queries (expand abbreviations). Output only 3 lines, no numbering.\nQuery: {query}"
    r = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=100
    )
    lines = [ln.strip("-• ") for ln in r.choices[0].message.content.strip().split("\n") if ln.strip()]
    return lines[:3]

def generate_hyde(query):
    prompt = f"Write a short 2-sentence hypothetical HR policy answer for this question (do not say you don't know).\nQuestion: {query}"
    r = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=80
    )
    return r.choices[0].message.content.strip()

raw_hits, rw_hits, hyde_hits, combo_hits = 0, 0, 0, 0
t_raw, t_rw, t_hyde = 0.0, 0.0, 0.0

for q, expected in vague_questions:
    # 1. Raw
    t0 = time.time()
    r_raw = vec_search(q, 5)
    t_raw += time.time() - t0
    raw_hits += int(expected in r_raw[:3])

    # 2. Query Rewriting + RRF
    t0 = time.time()
    rewrites = rewrite_query(q)
    r_lists = [r_raw] + [vec_search(rq, 5) for rq in rewrites]
    r_rw = rrf(r_lists)
    t_rw += time.time() - t0
    rw_hits += int(expected in r_rw[:3])

    # 3. HyDE
    t0 = time.time()
    hyp = generate_hyde(q)
    r_hyde = vec_search(hyp, 5)
    t_hyde += time.time() - t0
    hyde_hits += int(expected in r_hyde[:3])

    # 4. Bonus: Rewriting + HyDE with RRF
    r_combo = rrf(r_lists + [r_hyde])
    combo_hits += int(expected in r_combo[:3])

n = len(vague_questions)
print("=== SECOND HALF: STRATEGY COMPARISON TABLE ===")
print(f"{'Strategy':<28} | {'Hit@3':<7} | {'Avg Latency':<12} | {'Est. Cost'}")
print("-" * 68)
print(f"{'Raw Question':<28} | {raw_hits/n:.2f}    | {t_raw/n:.2f}s        | $0.00 (No LLM)")
print(f"{'Query Rewriting + RRF':<28} | {rw_hits/n:.2f}    | {t_rw/n:.2f}s        | 1 LLM call / query")
print(f"{'HyDE':<28} | {hyde_hits/n:.2f}    | {t_hyde/n:.2f}s        | 1 LLM call / query")
print(f"{'Bonus: Rewrite + HyDE (RRF)':<28} | {combo_hits/n:.2f}    | {(t_rw+t_hyde)/n:.2f}s        | 2 LLM calls / query")
