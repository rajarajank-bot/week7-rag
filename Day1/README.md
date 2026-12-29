# Week 7 - Day 1: RAG Tasks

## 1. RAG Idea Diagram
Question -> Embed Query -> Retrieve Relevant Facts (Qdrant) -> Build Prompt (Context + Question) -> LLM -> Grounded Answer

## 2. Why RAG is preferred over Fine-tuning for changing company knowledge
1. Easy Updates: Update documents in the vector database without retraining the model.
2. Cost & Speed: Indexing takes seconds, while fine-tuning requires expensive GPUs and hours.
3. Less Hallucination: Answers are grounded strictly in retrieved facts with fallback support.
4. Source Traceability: Easily cite exact source documents, pages, and sections.
5. Access Control: Filter retrieved documents per user role before sending to the LLM.

## 3. Context Token Budget Table (Task 2)
| k | Context Tokens | Chunks Used | Answer Correct (Y/N) |
| :--- | :---: | :---: | :---: |
| 2 | 91 | 2 | Y |
| 5 | 224 | 5 | Y |
| 10 | 419 | 10 | Y |

### Recommended Token Budget Split (8k Context Model)
- System Prompt: ~400 tokens
- Retrieved Context Chunks: ~5,000 tokens
- User Question: ~300 tokens
- Reserved Output: ~1,500 tokens
- Safety Buffer: ~992 tokens
