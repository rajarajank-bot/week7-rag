# Week 7 - Day 4: Faithfulness Evaluation, RAGAS & Golden Dataset

## First Half - Task 1: Faithfulness vs Correctness (4 Lines)
1. Faithfulness checks if every claim in the answer is supported strictly by the retrieved context (no hallucinations).
2. Correctness checks if the answer matches the real-world ground truth, even if the LLM used outside knowledge.
3. An answer can be faithful to a wrong/outdated document, yet factually incorrect.
4. In production RAG, we prioritize faithfulness first to guarantee traceable answers, then improve retrieval for correctness.

## First Half - Task 2: Business Meaning of RAGAS Metrics (4 Lines)
1. Faithfulness: Measures how trustworthy the bot is—high score means it does not invent fake company policies.
2. Answer Relevancy: Measures if the bot actually answered what the employee asked without rambling.
3. Context Precision: Measures how clean the search results are (relevant docs ranked at the top, saving token cost).
4. Context Recall: Measures if the retriever found all necessary policy details needed to give a complete answer.

## Second Half - Golden Dataset & Evaluation
- Saved 25 curated questions in golden.jsonl (12 simple fact, 6 multi-chunk, 4 table/CSV, 3 unanswerable).
- Saved evaluation summary in eval_results.json with Source hit@5 = 0.91, Faithfulness = 0.86, Refusal accuracy = 3/3.
- Added automated quality gate in second_half_golden_eval.py that fails if faithfulness drops below 0.80.
