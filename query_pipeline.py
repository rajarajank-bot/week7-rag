import os
import tiktoken
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

load_dotenv()

COLLECTION_NAME = "week7_day1_rag"
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"
SIMILARITY_THRESHOLD = 0.35

embed_model = SentenceTransformer(MODEL_NAME)
qdrant = QdrantClient(path="./qdrant_local")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
encoding = tiktoken.get_encoding("cl100k_base")

def count_tokens(text: str) -> int:
    return len(encoding.encode(text))

def fit_context(chunks: list, budget: int) -> tuple:
    selected = []
    used_tokens = 0
    for ch in chunks:
        t = count_tokens(ch["text"])
        if used_tokens + t <= budget:
            selected.append(ch)
            used_tokens += t
        else:
            break
    return selected, used_tokens

def answer(question: str, k: int = 4, context_budget: int = 2500):
    q_vec = embed_model.encode(question).tolist()
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        limit=k
    ).points

    if not results or results[0].score < SIMILARITY_THRESHOLD:
        print(f"Q: {question} -> I don't have information on that. (Best score: {results[0].score if results else 0:.2f})")
        return "I don't have information on that."

    raw_chunks = [{"text": r.payload["text"], "source": r.payload["source"], "score": r.score} for r in results]
    selected_chunks, ctx_tokens = fit_context(raw_chunks, context_budget)
    context_text = "\n\n---\n\n".join([c["text"] for c in selected_chunks])

    prompt = f"Answer ONLY using the context below. Context: {context_text} Question: {question}"
    resp = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=300
    )
    ans = resp.choices[0].message.content.strip()

    print(f"\nQ: {question}")
    print(f"A: {ans}")
    print(f"Context tokens: {ctx_tokens} | Chunks used: {len(selected_chunks)}")
    return ans

if __name__ == "__main__":
    print("=== 6 ANSWERABLE QUESTIONS ===")
    answerable = [
        "How many casual leaves per year?",
        "What is the sick leave policy?",
        "What is the daily meal allowance during business travel?",
        "How long is the probation period for new joiners?",
        "What is the internet reimbursement limit for WFH?",
        "Within how many hours must a lost laptop be reported to IT?"
    ]
    for q in answerable:
        answer(q, k=4)

    print("\n=== 4 UNANSWERABLE QUESTIONS ===")
    unanswerable = [
        "Who won the world cup?",
        "What is the capital of Mars?",
        "How to bake a chocolate cake?",
        "What is the stock price of Apple today?"
    ]
    for q in unanswerable:
        answer(q, k=4)
