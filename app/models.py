"""The shapes of the data going in and out of the API."""
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Kind = Literal["task", "goal", "note"]
Status = Literal["todo", "doing", "done"]
Priority = Literal["low", "medium", "high"]


class ItemCreate(BaseModel):
    kind: Kind = "task"
    title: str = Field(min_length=1, max_length=200)
    details: str = Field(default="", max_length=4000)
    category: str = Field(default="general", max_length=50)  # e.g. a module code
    due: Optional[date] = None
    priority: Priority = "medium"
    status: Status = "todo"
    goal_id: Optional[str] = None  # links a task to a goal
    owner: str = Field(default="", max_length=100)
    source: str = Field(default="", max_length=100)  # which notes it came from


class ItemUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    details: Optional[str] = Field(default=None, max_length=4000)
    category: Optional[str] = Field(default=None, max_length=50)
    due: Optional[date] = None
    priority: Optional[Priority] = None
    status: Optional[Status] = None
    goal_id: Optional[str] = None
    owner: Optional[str] = Field(default=None, max_length=100)


class Item(ItemCreate):
    id: str
    created: str


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class NotesIn(BaseModel):
    text: str = Field(min_length=1, max_length=12000)


class ActionItem(BaseModel):
    task: str = Field(min_length=1)
    owner: Optional[str] = None
    due: Optional[date] = None
    priority: Priority = "medium"

    @field_validator("priority", mode="before")
    @classmethod
    def default_priority(cls, value):
        return value if value in ("low", "medium", "high") else "medium"

    @field_validator("due", mode="before")
    @classmethod
    def drop_vague_dates(cls, value):
        # The model may answer "soon" or "": treat that as no date, not an error.
        try:
            return date.fromisoformat(value)
        except (TypeError, ValueError):
            return None


class NotesResult(BaseModel):
    title: str = "Notes"
    summary: str
    actions: list[ActionItem] = []
