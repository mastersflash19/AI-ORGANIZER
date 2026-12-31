"""All ChromaDB access lives here.

Each item is one Chroma record: the searchable text is the document,
and the structured fields (due date, status...) are metadata.
"""
import uuid
from datetime import datetime
from typing import Optional

import chromadb

from .models import Item, ItemCreate

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


class Store:
    def __init__(self, path: str, embedding_function=None, name: str = "items"):
        client = chromadb.PersistentClient(path=path)
        kwargs = {"name": name, "metadata": {"hnsw:space": "cosine"}}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self.col = client.get_or_create_collection(**kwargs)

    @staticmethod
    def _document(item: Item) -> str:
        return f"{item.kind}: {item.title}\ncategory: {item.category}\n{item.details}"

    @staticmethod
    def _metadata(item: Item) -> dict:
        data = item.model_dump(mode="json", exclude={"id"})
        # Chroma metadata cannot hold None, so store empty strings instead.
        return {k: ("" if v is None else v) for k, v in data.items()}

    @staticmethod
    def _item(item_id: str, meta: dict) -> Item:
        data = dict(meta)
        data["due"] = data.get("due") or None
        data["goal_id"] = data.get("goal_id") or None
        return Item(id=item_id, **data)

    def _save(self, item: Item) -> Item:
        self.col.upsert(
            ids=[item.id],
            documents=[self._document(item)],
            metadatas=[self._metadata(item)],
        )
        return item

    def add(self, new: ItemCreate) -> Item:
        item = Item(
            id=uuid.uuid4().hex[:10],
            created=datetime.now().isoformat(timespec="seconds"),
            **new.model_dump(),
        )
        return self._save(item)

    def get(self, item_id: str) -> Optional[Item]:
        res = self.col.get(ids=[item_id])
        if not res["ids"]:
            return None
        return self._item(res["ids"][0], res["metadatas"][0])

    def update(self, item: Item, changes: dict) -> Item:
        data = item.model_dump()
        data.update(changes)
        return self._save(Item.model_validate(data))

    def delete(self, item_id: str) -> None:
        self.col.delete(ids=[item_id])

    def all(self, kind=None, status=None, category=None) -> list[Item]:
        res = self.col.get()
        items = [self._item(i, m) for i, m in zip(res["ids"], res["metadatas"])]
        if kind:
            items = [x for x in items if x.kind == kind]
        if status:
            items = [x for x in items if x.status == status]
        if category:
            items = [x for x in items if x.category.lower() == category.lower()]
        # Soonest deadline first (no deadline goes last), then priority.
        return sorted(
            items,
            key=lambda x: (x.due is None, str(x.due or ""), PRIORITY_ORDER[x.priority]),
        )

    def search(self, query: str, n: int = 8) -> list[Item]:
        total = self.col.count()
        if total == 0:
            return []
        res = self.col.query(query_texts=[query], n_results=min(n, total))
        return [self._item(i, m) for i, m in zip(res["ids"][0], res["metadatas"][0])]
