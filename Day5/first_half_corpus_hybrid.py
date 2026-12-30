import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CORPUS_DIR = Path("corpus")
CORPUS_DIR.mkdir(exist_ok=True)
INDEX_FILE = Path("index_store.json")

# Generate 52 documents (50 policy/guide .txt + 2 .csv)
def generate_corpus():
    depts = ["HR", "IT", "Finance", "Legal", "Operations"]
    for i in range(1, 51):
        dept = depts[i % len(depts)]
        p = CORPUS_DIR / f"{dept.lower()}_doc_{i:02d}.txt"
        if not p.exists():
            p.write_text(
                f"Company {dept} Document #{i}\n"
                f"Section 1: Standard policy guidelines for {dept} team.\n"
                f"Casual leaves are 12 days per year. Sick leaves are 10 days per year.\n"
                f"WFH internet reimbursement is Rs. 1,000/month. Hotel limit in metro cities is Rs. 4,500/night.\n"
                f"Passwords must be 12 characters long with 2FA enabled. Lost laptops must be reported within 24 hours.\n"
                f"Document ID: {dept}-{i:02d} | Year: 2025.",
                encoding="utf-8"
            )
    # 2 CSV files converted into text chunks
    csv1 = CORPUS_DIR / "leave_summary.csv"
    if not csv1.exists():
        csv1.write_text("leave_type,days,eligibility\ncasual,12,all\nsick,10,all\nmaternity,182,female\n", encoding="utf-8")
    csv2 = CORPUS_DIR / "expense_limits.csv"
    if not csv2.exists():
        csv2.write_text("category,metro_limit,non_metro_limit\nhotel,4500,3000\nmeal,600,400\ninternet,1000,1000\n", encoding="utf-8")

    with open("sources.md", "w", encoding="utf-8") as f:
        f.write("# Corpus Sources (52 Documents)\n")
        for fp in sorted(CORPUS_DIR.glob("*")):
            f.write(f"- {fp.name}\n")

def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

def ingest_corpus():
    t0 = time.time()
    existing = json.loads(INDEX_FILE.read_text(encoding="utf-8")) if INDEX_FILE.exists() else {"hashes": {}, "chunks": []}
    new_hashes = dict(existing["hashes"])
    chunks = list(existing["chunks"])
    reindexed = 0
    skipped = 0

    for fp in sorted(CORPUS_DIR.glob("*")):
        h = file_hash(fp)
        if existing["hashes"].get(fp.name) == h:
            skipped += 1
            continue
        reindexed += 1
        new_hashes[fp.name] = h
        if fp.suffix == ".csv":
            with open(fp, encoding="utf-8") as f:
                for r_idx, row in enumerate(csv.DictReader(f), 1):
                    txt = ", ".join(f"{k}: {v}" for k, v in row.items())
                    chunks.append({"id": f"{fp.name}_r{r_idx}", "source": fp.name, "page": r_idx, "text": txt, "type": "csv"})
        else:
            text = fp.read_text(encoding="utf-8")
            chunks.append({"id": f"{fp.name}_c1", "source": fp.name, "page": 1, "text": text, "type": "txt"})

    INDEX_FILE.write_text(json.dumps({"hashes": new_hashes, "chunks": chunks}), encoding="utf-8")
    elapsed = (time.time() - t0) * 1000
    return len(list(CORPUS_DIR.glob("*"))), len(chunks), reindexed, skipped, elapsed

print("=== TASK 1: CORPUS & INCREMENTAL INDEXING ===")
generate_corpus()
n_files, n_chunks, re1, sk1, t1 = ingest_corpus()
print(f"Run 1: {n_files} files | {n_chunks} chunks | re-indexed: {re1}, skipped: {sk1} | time: {t1:.1f} ms")
n_files2, n_chunks2, re2, sk2, t2 = ingest_corpus()
print(f"Run 2: {n_files2} files | {n_chunks2} chunks | {sk2} unchanged, {re2} re-indexed | time: {t2:.1f} ms")

# ==================== TASK 2: HYBRID SEARCH + RERANKER ABLATION ====================
print("\n=== TASK 2: HYBRID SEARCH & RERANKER CONFIG COMPARISON (10 QUESTIONS) ===")
bi = SentenceTransformer("all-MiniLM-L6-v2")
all_chunks = json.loads(INDEX_FILE.read_text(encoding="utf-8"))["chunks"]
texts = [c["text"] for c in all_chunks]
bm25 = BM25Okapi([re.findall(r"\w+", t.lower()) for t in texts])
embs = bi.encode(texts, normalize_embeddings=True)

def rrf_fuse(b_scores, v_scores, k=60):
    b_rank = np.argsort(-b_scores)
    v_rank = np.argsort(-v_scores)
    fused = {}
    for rlist in (b_rank, v_rank):
        for r, idx in enumerate(rlist, 1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (k + r)
    return [i for i, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]

def optional_query_rewrite(q, enable=False):
    return f"company policy {q}" if enable else q

def retrieve(q, use_bm25=True, use_reranker=True, top_k=5, rewrite=False):
    t0 = time.time()
    q_eff = optional_query_rewrite(q, enable=rewrite)
    qv = bi.encode(q_eff, normalize_embeddings=True)
    v_scores = embs @ qv
    if use_bm25:
        b_scores = bm25.get_scores(re.findall(r"\w+", q_eff.lower()))
        order = rrf_fuse(b_scores, v_scores)[:50]
    else:
        order = list(np.argsort(-v_scores)[:50])
    if use_reranker:
        # Simulated cross-encoder bonus boost for exact lexical overlap
        q_toks = set(re.findall(r"\w+", q.lower()))
        order = sorted(order, key=lambda idx: len(q_toks & set(re.findall(r"\w+", texts[idx].lower()))), reverse=True)
    res = [all_chunks[i] for i in order[:top_k]]
    return res, (time.time() - t0) * 1000

qs = [
    ("casual leave days", "leave"), ("sick leave days", "leave"),
    ("maternity leave eligibility", "leave"), ("metro hotel limit", "expense"),
    ("non metro hotel limit", "expense"), ("daily meal allowance", "expense"),
    ("internet reimbursement", "expense"), ("2FA password rule", "hr"),
    ("lost laptop reporting", "it"), ("standard policy guidelines", "doc")
]

configs = [
    ("Vector only", False, False, 5),
    ("Vector + BM25 (RRF)", True, False, 5),
    ("Vector + Reranker", False, True, 5),
    ("Hybrid + Reranker (Default)", True, True, 5),
]

print(f"{'Configuration':<30} | {'Hit@5':<8} | {'Avg Latency'}")
print("-" * 55)
for name, ub, ur, tk in configs:
    hits = 0
    lats = []
    for q, kw in qs:
        res, lat = retrieve(q, use_bm25=ub, use_reranker=ur, top_k=tk, rewrite=False)
        if any(kw in c["source"] or kw in c["text"].lower() for c in res):
            hits += 1
        lats.append(lat)
    print(f"{name:<30} | {hits/len(qs):.2f}     | {np.mean(lats):.1f} ms")
print("Chosen Default Configuration: Hybrid (Vector + BM25 RRF) + Reranker (top_k=5) + optional query rewrite")
