# AI Organizer

Tasks, goals and notes for students, built with FastAPI, ChromaDB and Groq.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# put your Groq key in .env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the app, or http://127.0.0.1:8000/docs for the API.
The first item you add downloads ChromaDB's embedding model, so it needs internet and takes a while.

Run the tests with `python -m pytest`.

## How it fits together

| File | Job |
|---|---|
| `app/models.py` | What an item looks like (Pydantic) |
| `app/store.py` | Save, filter and search items in ChromaDB |
| `app/llm.py` | Prompts and Groq calls |
| `app/main.py` | API routes |
| `static/index.html` | Small web page |

ChromaDB handles search by meaning. Due dates, sorting and goal progress are plain Python,
so they are exact and cost no AI calls. Groq is only used for quick add, ask and plan.

## Limits of this version

- One user, no login. Keep it on your own computer.
- Filtering loads every item, which is fine for hundreds but not for huge collections.
- "Ask" sees the closest matches plus the 20 most urgent open tasks, not everything.

## Ideas for next steps

1. Upload lecture notes or module outlines (PDF) and pull out deadlines.
2. Weekly review: what got done and what slipped.
3. Reminders by email or Telegram.
4. Logins and a hosted database, if other people will use it.
