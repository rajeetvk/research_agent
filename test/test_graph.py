import asyncio
from types import SimpleNamespace

from research_agent import graph


def fake_search_pdf(question):
    return [(54, "The model works well.", 0.1), (12, "Some text is ambiguous.", 0.2)]


def test_search_fills_context(monkeypatch):
    monkeypatch.setattr(graph, "search_pdf", fake_search_pdf)

    result = asyncio.run(graph.search({"question": "Does it work?"}))

    assert "[page 54] The model works well." in result["context"]
    assert "[page 12] Some text is ambiguous." in result["context"]


class FakeModels:
    def __init__(self):
        self.prompts = []

    async def generate_content(self, model, contents):
        self.prompts.append(contents)
        return SimpleNamespace(text=f"reply {len(self.prompts)}")


def test_graph_gives_pdf_text_to_writer(monkeypatch):
    fake = FakeModels()
    fake_client = SimpleNamespace(aio=SimpleNamespace(models=fake))
    monkeypatch.setattr(graph, "client", fake_client)
    monkeypatch.setattr(graph, "search_pdf", fake_search_pdf)

    result = asyncio.run(graph.graph.ainvoke({"question": "Does it work?"}))

    assert result["plan"] == "reply 1"
    assert result["answer"] == "reply 2"
    assert len(fake.prompts) == 2
    assert "The model works well." in fake.prompts[1]
