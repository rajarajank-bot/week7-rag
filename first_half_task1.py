import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"

questions = [
    "How many casual leaves per year does our company give?",
    "What is the daily meal allowance during business travel?",
    "How long is the probation period for new joiners?",
    "What is the internet reimbursement limit for WFH?",
    "Within how many hours must a lost laptop be reported to IT?"
]

context = open("docs/leave_policy.txt").read() + "\n" + \
          open("docs/expense_reimbursement.txt").read() + "\n" + \
          open("docs/onboarding_guide.txt").read() + "\n" + \
          open("docs/wfh_policy.txt").read() + "\n" + \
          open("docs/it_security_policy.txt").read()

print("=== BEFORE CONTEXT (LLM Guessing / Hallucinating) ===")
for i, q in enumerate(questions, 1):
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": q}],
        max_tokens=80
    )
    print(f"Q{i}: {q}\nA{i}: {r.choices[0].message.content.strip()}\n")

print("=== AFTER CONTEXT (Grounded Answer) ===")
for i, q in enumerate(questions, 1):
    prompt = f"Answer ONLY using the context below. Context:\n{context}\n\nQuestion: {q}"
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=80
    )
    print(f"Q{i}: {q}\nA{i}: {r.choices[0].message.content.strip()}\n")
