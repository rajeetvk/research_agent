import asyncio
import os
from typing import TypedDict

from dotenv import load_dotenv
from google import genai
from langgraph.graph import END, START, StateGraph

from research_agent.rag import search as search_pdf

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"


class State(TypedDict, total=False):
    question: str
    plan: str
    context: str
    answer: str


async def planner(state: State):
    prompt = f"Write a short 3-point plan to answer: {state['question']}"
    resp = await client.aio.models.generate_content(model=MODEL, contents=prompt)
    return {"plan": resp.text}


async def search(state: State):
    rows = await asyncio.to_thread(search_pdf, state["question"])
    parts = []
    for page, text, _distance in rows:
        parts.append(f"[page {page}] {text}")
    return {"context": "\n\n".join(parts)}


async def writer(state: State):
    prompt = (
        f"Question: {state['question']}\n\n"
        f"Plan: {state['plan']}\n\n"
        f"Context from the PDF:\n{state['context']}\n\n"
        "Write a clear answer to the question. "
        "The plan is only a rough guide: skip any point the context does not support, "
        "and do not mention the plan or the skipped points. "
        "Use only the context, and mention the page for each fact, like [page 5]. "
        "If the context does not have the answer, say so."
    )
    resp = await client.aio.models.generate_content(model=MODEL, contents=prompt)
    return {"answer": resp.text}


builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("search", search)
builder.add_node("writer", writer)
builder.add_edge(START, "planner")
builder.add_edge("planner", "search")
builder.add_edge("search", "writer")
builder.add_edge("writer", END)
graph = builder.compile()


if __name__ == "__main__":
    result = asyncio.run(graph.ainvoke({"question": "What is RAG?"}))
    print("PLAN:\n", result["plan"])
    print("\nANSWER:\n", result["answer"])