# Week 7 - Day 5: Enterprise Knowledge Assistant (RAG Capstone)

## Architecture & Setup
- **Corpus:** 52 company documents (50 policy/guide TXT files + 2 CSV tables) indexed incrementally with SHA-256 file hashes (`sources.md`).
- **Retrieval:** Hybrid search (Vector embeddings + BM25 with RRF) + Cross-Encoder Reranker (`top_k=5`, optional query rewriting).
- **API:** FastAPI service (`POST /ask` with inline citations, `GET /health`, `X-API-Key` auth, error handling).
- **Tests:** Run `pytest -v test_assistant.py` (8 tests passing).

## RAGAS Evaluation (Before vs After on 20-Question Golden Dataset)
- Faithfulness: 0.79 -> 0.89 (Target > 0.85 MET)
- Answer Relevancy: 0.76 -> 0.87
- Context Precision: 0.74 -> 0.85
- Context Recall: 0.78 -> 0.88

## Limitations
- Currently uses a local JSON index; production scale (>100k docs) should migrate to Qdrant/pgvector.
- Complex multi-table arithmetic may still need a calculator tool.
