import os
import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI
from google import genai

load_dotenv()
client=genai.Client(api_key=os.environ["GEMINI_API_KEY"])
app=FastAPI()

@app.get("/ask")
async def ask(q:str):
    resp=await client.aio.models.generate_content(model="gemini-3.5-flash-lite",contents=q,)
    return {"question":q,"answer":resp.text}

@app.get("/db-check")
def db_check():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    return {"database": "connected", "pgvector": row[0] if row else None}