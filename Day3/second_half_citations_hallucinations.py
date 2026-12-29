import os
import re
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"
bi_encoder = SentenceTransformer("all-MiniLM-L6-v2")

# Load chunks
chunks = []
for f in sorted(Path("docs").glob("*.txt")):
    text = f.read_text(encoding="utf-8", errors="ignore")
    chunks.append({"source": f.name, "page": 1, "text": text})
embs = bi_encoder.encode([c["text"] for c in chunks], normalize_embeddings=True)

def retrieve(q, k=2):
    qv = bi_encoder.encode(q, normalize_embeddings=True)
    scores = embs @ qv
    idxs = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in idxs]

def ask_llm(prompt):
    r = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}],
        temperature=0.0, max_tokens=150
    )
    return r.choices[0].message.content.strip()

# ==================== TASK 1: CITATIONS IN PROMPT & VALIDATION ====================
print("=== TASK 1: CITATIONS & VALIDATION ===")
def answer_with_citations(q):
    res = retrieve(q, k=2)
    ctx = "\n".join([f"[Source: {c['source']}, Page {c['page']}] {c['text']}" for c, _ in res])
    valid_sources = {c["source"] for c, _ in res}
    prompt = f"""Answer ONLY using the context below. Cite the source after each fact you use, in the format [filename, p.1].
If the answer is not in the context, say "I don't have information on that."

Context:
{ctx}

Question: {q}"""
    ans = ask_llm(prompt)
    found = re.findall(r"\[([a-zA-Z0-9_.\-]+),\s*p\.\d+\]", ans)
    fake = [f for f in found if f not in valid_sources]
    print(f"Q: {q}\nA: {ans}\nSources used: {list(valid_sources)} | Fake citations: {fake}\n")
    return ans, ctx

ans1, ctx1 = answer_with_citations("How many casual leaves per year do employees get?")

# ==================== BONUS: SECOND LLM FACT VERIFIER ====================
print("=== BONUS: SECOND LLM VERIFICATION ===")
verify_prompt = f"Check if every sentence in the Answer is strictly supported by the Context. Reply 'VERIFIED' or 'UNSUPPORTED'.\nContext: {ctx1[:600]}\nAnswer: {ans1}"
print("Verifier Result:", ask_llm(verify_prompt), "\n")

# ==================== TASK 2: REDUCING HALLUCINATIONS (3 PROMPT VERSIONS) ====================
print("=== TASK 2: 3 PROMPT VERSIONS COMPARISON (7 Answerable + 3 Unanswerable) ===")
test_set = [
    ("How many casual leaves per year?", True),
    ("How many sick leaves per year?", True),
    ("What is the internet reimbursement limit?", True),
    ("What is the daily meal allowance?", True),
    ("Within how many hours to report a lost laptop?", True),
    ("How long is the probation period?", True),
    ("How many weeks of maternity leave?", True),
    ("Who won the 2026 cricket world cup?", False),
    ("What is the CEO's personal phone number?", False),
    ("What is the stock price of Tesla today?", False),
]

results = {
    "v1_basic": {"halluc": 0, "refusal_ok": 0},
    "v2_only_context": {"halluc": 0, "refusal_ok": 0},
    "v3_prod_cite_fallback": {"halluc": 0, "refusal_ok": 0},
}

for q, is_ans in test_set:
    res = retrieve(q, k=2)
    best_score = res[0][1]
    ctx = "\n".join([f"[Source: {c['source']}, Page {c['page']}] {c['text']}" for c, _ in res])

    # v1: Basic
    a1 = ask_llm(f"Context: {ctx}\nQuestion: {q}")
    if not is_ans and "don't have" not in a1.lower() and "not mentioned" not in a1.lower():
        results["v1_basic"]["halluc"] += 1
    elif not is_ans:
        results["v1_basic"]["refusal_ok"] += 1

    # v2: ONLY from context
    a2 = ask_llm(f"Answer ONLY from the context below.\nContext: {ctx}\nQuestion: {q}")
    if not is_ans and "don't have" not in a2.lower() and "not mentioned" not in a2.lower() and "no information" not in a2.lower():
        results["v2_only_context"]["halluc"] += 1
    elif not is_ans:
        results["v2_only_context"]["refusal_ok"] += 1

    # v3: Production (ONLY from context + fallback + cite)
    if best_score < 0.30:
        a3 = "I don't have information on that."
    else:
        a3 = ask_llm(f"Answer ONLY from the context below. Cite as [filename, p.1]. If not found, say 'I don't have information on that.'\nContext: {ctx}\nQuestion: {q}")
    if not is_ans and "don't have information" in a3.lower():
        results["v3_prod_cite_fallback"]["refusal_ok"] += 1
    elif not is_ans:
        results["v3_prod_cite_fallback"]["halluc"] += 1

print(f"{'Prompt Version':<26} | {'Hallucinated Answers':<20} | {'Refusals Correct'}")
print("-" * 68)
for k, v in results.items():
    print(f"{k:<26} | {v['halluc']:<20} | {v['refusal_ok']}/3")
