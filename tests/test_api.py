"""Runs without a Groq key or a model download: both are replaced with fakes."""
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient

from app import main
from app.models import ItemCreate
from app.store import Store


class FakeEmbedding(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [[1.0 + t.lower().count(w) * 5 for w in ("stats", "gym", "python")] for t in input]


class FakeLLM:
    def parse_item(self, text):
        return ItemCreate(title=text)

    def answer(self, question, items):
        return f"{len(items)} items"

    def plan(self, items, focus):
        return ", ".join(x.title for x in items)


@pytest.fixture
def client(tmp_path):
    store = Store(str(tmp_path), embedding_function=FakeEmbedding())
    main.app.dependency_overrides[main.get_store] = lambda: store
    main.app.dependency_overrides[main.get_llm] = lambda: FakeLLM()
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def add(client, **data):
    res = client.post("/items", json=data)
    assert res.status_code == 201, res.text
    return res.json()


def test_goal_progress_and_update(client):
    goal = add(client, kind="goal", title="Pass stats")
    task = add(client, title="Stats tutorial", goal_id=goal["id"], due="2027-01-05")
    add(client, title="Past paper", goal_id=goal["id"])
    res = client.patch(f"/items/{task['id']}", json={"status": "done"})
    assert res.json()["due"] == "2027-01-05"
    assert client.get("/goals/progress").json()[0]["percent"] == 50
    assert client.patch(f"/items/{task['id']}", json={"due": None}).json()["due"] is None
    assert client.patch(f"/items/{task['id']}", json={"title": None}).status_code == 422


def test_sorting_search_delete(client):
    add(client, title="gym")
    stats = add(client, title="stats", due="2027-01-02")
    assert client.get("/items").json()[0]["title"] == "stats"
    assert client.get("/search", params={"q": "stats"}).json()[0]["title"] == "stats"
    assert client.delete(f"/items/{stats['id']}").status_code == 204
    assert client.delete(f"/items/{stats['id']}").status_code == 404


def test_ai_routes_and_bad_goal(client):
    assert client.post("/plan").json()["plan"].startswith("Nothing open")
    assert client.post("/quick-add", json={"text": "Learn python"}).status_code == 201
    assert client.post("/ask", json={"text": "python?"}).json()["answer"] == "1 items"
    assert client.post("/plan").json()["plan"] == "Learn python"
    assert client.post("/items", json={"title": "x", "goal_id": "nope"}).status_code == 422
    assert client.get("/").status_code == 200
