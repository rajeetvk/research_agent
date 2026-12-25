import asyncio
import os
from typing import TypedDict

from dotenv import load_dotenv
from google import genai
from langgraph.graph import END, START, StateGraph

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"


class State(TypedDict):
    question: str
    plan: str
    answer: str


async def planner(state: State):
    prompt = f"Write a short 3-point plan to answer: {state['question']}"
    resp = await client.aio.models.generate_content(model=MODEL, contents=prompt)
    return {"plan": resp.text}


async def writer(state: State):
    prompt = f"Question: {state['question']}\nPlan: {state['plan']}\nWrite a clear answer that follows the plan."
    resp = await client.aio.models.generate_content(model=MODEL, contents=prompt)
    return {"answer": resp.text}


builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("writer", writer)
builder.add_edge(START, "planner")
builder.add_edge("planner", "writer")
builder.add_edge("writer", END)
graph = builder.compile()


if __name__ == "__main__":
    result = asyncio.run(graph.ainvoke({"question": "What is RAG?"}))
    print("PLAN:\n", result["plan"])
    print("\nANSWER:\n", result["answer"])