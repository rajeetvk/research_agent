import os

import psycopg
from fastapi import FastAPI

from research_agent.graph import graph

app = FastAPI()


@app.get("/ask")
async def ask(q: str):
    result = await graph.ainvoke({"question": q})
    return {"question": q, "plan": result["plan"], "answer": result["answer"]}


@app.get("/db-check")
def db_check():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    return {"database": "connected", "pgvector": row[0] if row else None}