# Week 7 - Day 2: Advanced Retrieval (BM25, RRF, Query Rewriting, HyDE)

## First Half: BM25 vs Vector Search & RRF
- **Hit@3 Summary:** BM25: `1.00` | Vector: `1.00`
- **Hybrid Search (RRF, k=60):**
  - Weight `0.3` (BM25=0.3, Vector=0.7) -> Hybrid Hit@3: `1.00`
  - Weight `0.5` (BM25=0.5, Vector=0.5) -> Hybrid Hit@3: `1.00`
  - Weight `0.7` (BM25=0.7, Vector=0.3) -> Hybrid Hit@3: `1.00`
- **Default Recommendation:** Weight `0.5` (balanced) gives equal importance to exact keywords and semantic meaning.

### Where each method wins (4 lines)
1. **BM25** excels at exact keyword matches such as policy codes, numbers (`12`, `Rs. 1,000`), and specific names.
2. **Vector Search** wins on meaning-based queries where the user uses synonyms or paraphrases not present in the document.
3. **Hybrid Search (RRF)** combines the strengths of both, preventing missed results when either exact words or semantics fail alone.
4. **Weight Tuning** lets you lean toward BM25 for technical/code-heavy docs or toward Vector for conversational/natural-language queries.

## Second Half: Query Rewriting & HyDE Comparison Table
| Strategy | Hit@3 | Avg Latency | Est. Cost |
| :--- | :---: | :---: | :--- |
| Raw Question | 1.00 | 0.02s | $0.00 (No LLM) |
| Query Rewriting + RRF | 1.00 | 3.54s | 1 LLM call / query |
| HyDE | 0.60 | 3.56s | 1 LLM call / query |
| Bonus: Rewrite + HyDE (RRF) | 1.00 | 7.10s | 2 LLM calls / query |

### When to use each in Production
- **Raw / Hybrid Search:** Default for fast, low-cost queries with clear terms.
- **Query Rewriting + RRF:** Best when users type short, vague, or abbreviation-heavy queries.
- **HyDE:** Helpful for conceptual questions when phrasing differs heavily from docs, but can hurt factual accuracy if the hypothetical answer hallucinates wrong terms (as seen in the `0.60` score here).
