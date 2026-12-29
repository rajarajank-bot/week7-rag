# Week 7 - Day 3: Reranking, Metadata Filtering, Citations & Hallucination Reduction

## First Half - Task 1: Bi-Encoder vs Cross-Encoder (5 Lines)
1. **Bi-Encoder** embeds the query and documents separately, making it very fast for retrieving top-50 candidates.
2. **Cross-Encoder** feeds the query and document together into the transformer for full token-to-token attention.
3. Cross-Encoders are much more accurate at ranking relevance, especially for nuanced questions.
4. However, Cross-Encoders are slower, so they are used only to rerank a small candidate pool (e.g., top-20 or top-50).
5. Choosing **20 candidates** balances strong ranking accuracy with fast response latency.

## First Half - Task 2: Metadata Filtering & Access Control
- Added metadata fields: doc_type, department, year, confidentiality.
- Auto-detected department from queries using keywords and logged filters per query.
- Excluded outdated documents (year < 2025) and enforced role-based access control (public users cannot access confidential IT documents).

## Second Half - Final Production Prompt
Answer ONLY from the context below. Cite the source after each fact in the format [filename, p.1].
If the answer is not present in the context, reply: "I don't have information on that."
