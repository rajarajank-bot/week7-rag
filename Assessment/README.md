# Week 7 - Weekly Assessment: Policy Q&A Assistant (RAG)

## Summary of Results (Business Terms)
Our Policy Q&A Assistant reliably answers employee questions strictly from verified company documents, cites exact sources, and refuses out-of-scope queries instead of guessing.
After adding hybrid search (BM25 + Vector RRF), reranking, and metadata filtering (removing outdated 2023 policies), Faithfulness improved from 0.80 to 0.88 (above the 0.85 target) and Context Precision rose from 0.70 to 0.80.
This reduces policy misinformation risk and cuts manual HR lookup time.

## Files Included
- task1_rag_fallback.py: 8-doc idempotent indexing, fit_context() budget, fallback, 6+4 tests
- task2_advanced_retrieval.py: BM25, Vector, RRF, Reranker, Query Rewriting, Metadata Filter
- task3_api.py: Citation regex validator, prompt v1/v2/v3 comparison, manual faithfulness, FastAPI /ask
- task4_golden_ragas.py: golden.jsonl (15 questions), RAGAS Before/After, failure analysis
