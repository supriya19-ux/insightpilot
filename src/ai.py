"""LLM layer: natural language to SQL, and business insights."""
import os
import anthropic

SCHEMA = """DuckDB tables:
customers(customer_id, city, channel, signup_date)
orders(order_id, customer_id, order_date, category, amount)  -- amount in INR"""

def _ask(system, prompt):
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    msg = client.messages.create(
        model=os.getenv("LLM_MODEL", "claude-haiku-5-5"), max_tokens=1000,
        system=system, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if b.type == "text").strip()

def to_sql(question):
    reply = _ask(f"Write one DuckDB SELECT query. Return only SQL.\n{SCHEMA}", question)
    return reply.replace("```sql", "").replace("```", "").strip()

def explain(question, df):
    return _ask("You are a data analyst. Give 3 short insights and 1 action. "
                "Use only the data shown.",
                f"Question: {question}\nResult (first 30 rows):\n{df.head(30).to_csv(index=False)}")
