"""FastAPI routes."""
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Optional

import groq
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from . import llm as llm_module
from .models import Item, ItemCreate, ItemUpdate, Kind, NotesIn, NotesResult, Status, TextIn
from .store import Store

load_dotenv()
app = FastAPI(title="AI Organizer")
INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


store_lock = threading.Lock()


@lru_cache
def create_store() -> Store:
    return Store(os.getenv("CHROMA_PATH", "./data"))


def get_store() -> Store:
    # The page sends several requests at once. The lock stops two of them
    # opening ChromaDB at the same time, which crashes it.
    with store_lock:
        return create_store()


def get_llm():
    model = llm_module.from_env()
    if model is None:
        raise HTTPException(503, "Add GROQ_API_KEY to your .env file to use AI features.")
    return model


@app.exception_handler(groq.APIError)
def groq_error(request, exc: groq.APIError):
    if isinstance(exc, groq.RateLimitError):
        return JSONResponse({"detail": "Groq rate limit reached. Try again later."}, 429)
    return JSONResponse({"detail": f"Groq request failed: {exc.message}"}, 502)


def find(item_id: str, store: Store) -> Item:
    item = store.get(item_id)
    if item is None:
        raise HTTPException(404, "Item not found")
    return item


def check_goal(goal_id: Optional[str], store: Store) -> None:
    if goal_id:
        goal = store.get(goal_id)
        if goal is None or goal.kind != "goal":
            raise HTTPException(422, "goal_id must be the id of an existing goal")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(INDEX)


@app.post("/items", response_model=Item, status_code=201)
def create_item(new: ItemCreate, store: Store = Depends(get_store)):
    check_goal(new.goal_id, store)
    return store.add(new)


@app.get("/items", response_model=list[Item])
def list_items(
    kind: Optional[Kind] = None,
    status: Optional[Status] = None,
    category: Optional[str] = None,
    store: Store = Depends(get_store),
):
    return store.all(kind, status, category)


@app.patch("/items/{item_id}", response_model=Item)
def update_item(item_id: str, patch: ItemUpdate, store: Store = Depends(get_store)):
    item = find(item_id, store)
    changes = patch.model_dump(exclude_unset=True)
    # Only due and goal_id may be cleared with null.
    if any(v is None and k not in ("due", "goal_id") for k, v in changes.items()):
        raise HTTPException(422, "Only 'due' and 'goal_id' can be set to null")
    check_goal(changes.get("goal_id"), store)
    return store.update(item, changes)


@app.delete("/items/{item_id}", status_code=204)
def delete_item(item_id: str, store: Store = Depends(get_store)):
    find(item_id, store)
    store.delete(item_id)
    return Response(status_code=204)


@app.get("/search", response_model=list[Item])
def search(q: str = Query(min_length=1), n: int = Query(8, ge=1, le=30),
           store: Store = Depends(get_store)):
    return store.search(q, n)


@app.get("/goals/progress")
def goal_progress(store: Store = Depends(get_store)):
    tasks = store.all(kind="task")
    result = []
    for goal in store.all(kind="goal"):
        linked = [t for t in tasks if t.goal_id == goal.id]
        done = sum(t.status == "done" for t in linked)
        result.append({
            "id": goal.id, "title": goal.title, "done": done, "total": len(linked),
            "percent": round(100 * done / len(linked)) if linked else 0,
        })
    return result


@app.post("/quick-add", response_model=Item, status_code=201)
def quick_add(body: TextIn, store: Store = Depends(get_store), ai=Depends(get_llm)):
    try:
        new = ai.parse_item(body.text)
    except (json.JSONDecodeError, ValidationError, AttributeError):
        raise HTTPException(502, "The model returned something unusable. Try rephrasing.")
    return store.add(new)


@app.post("/notes", response_model=NotesResult)
def read_notes(body: NotesIn, ai=Depends(get_llm)):
    # Nothing is saved here: the page lets you choose which actions to keep.
    try:
        return ai.parse_notes(body.text)
    except ValidationError:
        raise HTTPException(502, "The model returned something unusable. Try again.")


@app.post("/ask")
def ask(body: TextIn, store: Store = Depends(get_store), ai=Depends(get_llm)):
    # Semantic matches find relevant notes; the open tasks cover questions like
    # "what is due this week?", which similarity search alone handles badly.
    found = store.search(body.text, 8)
    upcoming = [t for t in store.all(kind="task") if t.status != "done"][:20]
    items = list({x.id: x for x in found + upcoming}.values())
    return {"answer": ai.answer(body.text, items), "used": [x.title for x in items]}


@app.post("/plan")
def plan(focus: str = Query("", max_length=300), store: Store = Depends(get_store),
         ai=Depends(get_llm)):
    open_items = [x for x in store.all() if x.status != "done" and x.kind != "note"]
    if not open_items:
        return {"plan": "Nothing open. Add a task or goal first."}
    goals = [x for x in open_items if x.kind == "goal"][:10]
    tasks = [x for x in open_items if x.kind == "task"][:25]
    return {"plan": ai.plan(tasks + goals, focus)}
