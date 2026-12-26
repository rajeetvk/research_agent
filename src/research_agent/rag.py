import os
import sys
import time

import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types

from research_agent.ingest import load_chunks

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
EMBED_MODEL = "gemini-embedding-2"
DIM = 768
DB_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/research"
)


BATCH = 45  # free tier allows 100 per minute


def embed(texts: list[str]) -> list[str]:
    vectors = []
    for i in range(0, len(texts), BATCH):
        if i > 0:
            print(f"{i}/{len(texts)} done, waiting 35s...")
            time.sleep(35)
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=[
                types.Content(parts=[types.Part.from_text(text=t)])
                for t in texts[i : i + BATCH]
            ],
            config=types.EmbedContentConfig(output_dimensionality=DIM),
        )
        vectors += [str(e.values) for e in resp.embeddings or []]
    return vectors


def save_pdf(path: str) -> int:
    chunks = load_chunks(path)
    vectors = embed([f"title: none | text: {c['text']}" for c in chunks])
    rows = [(c["page"], c["text"], v) for c, v in zip(chunks, vectors, strict=True)]
    with psycopg.connect(DB_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            f"""CREATE TABLE IF NOT EXISTS chunks (
                id serial PRIMARY KEY, page int, text text, embedding vector({DIM}))"""
        )
        conn.execute("TRUNCATE chunks")  # remove old rows, so no duplicates
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (page, text, embedding) VALUES (%s, %s, %s)", rows
            )
    return len(rows)


def search(question: str, k: int = 4):
    vector = embed([f"task: search result | query: {question}"])[0]
    with psycopg.connect(DB_URL) as conn:
        return conn.execute(
            """SELECT page, text, embedding <=> %s::vector AS distance
               FROM chunks ORDER BY distance LIMIT %s""",
            (vector, k),
        ).fetchall()


def is_saved() -> bool:
    with psycopg.connect(DB_URL) as conn:
        # to_regclass gives NULL (None in Python) when the table does not exist
        row = conn.execute("SELECT to_regclass('chunks')").fetchone()
        return row is not None and row[0] is not None


if __name__ == "__main__":
    # first run saves the PDF by itself; use "save" to store it again after a change
    if "save" in sys.argv or not is_saved():
        print("Saving the PDF, this takes about 2 minutes...")
        print("Saved chunks:", save_pdf("data/Final_Project_Report.pdf"))
    for page, text, distance in search(input("Ask about your PDF: ")):
        print(f"\npage {page} | distance {distance:.3f}\n{text[:200]}")