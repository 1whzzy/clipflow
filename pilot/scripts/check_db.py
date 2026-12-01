r"""Check that the local Postgres (docker-compose.yml) works as the LangGraph checkpointer.

Runs a tiny graph that pauses for a human, closes the database connection (like a restart),
then resumes the paused run from a fresh connection. Prints OK or the problem.

    .\.venv\Scripts\python.exe pilot\scripts\check_db.py
"""
import sys
import uuid
from typing import TypedDict

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from llm import env_value


class State(TypedDict, total=False):
    steps: list[str]
    approved: bool


def prepare(state):
    return {"steps": ["prepare"]}


def confirm(state):
    return {"approved": interrupt({"question": "approve?"})}


def finish(state):
    return {"steps": state["steps"] + ["finish"]}


def build(saver):
    g = StateGraph(State)
    g.add_node("prepare", prepare)
    g.add_node("confirm", confirm)
    g.add_node("finish", finish)
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "confirm")
    g.add_edge("confirm", "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=saver)


def main():
    url = env_value("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is missing from .env (see .env.example).")
    cfg = {"configurable": {"thread_id": f"check-db-{uuid.uuid4().hex[:8]}"}}

    try:
        with PostgresSaver.from_conn_string(url) as saver:
            saver.setup()  # creates the checkpoint tables; safe to run again
            result = build(saver).invoke({}, cfg)
            if "__interrupt__" not in result:
                sys.exit("FAIL: the graph did not pause.")
            print("paused, connection closed")

        with PostgresSaver.from_conn_string(url) as saver:  # a fresh connection, as after a restart
            result = build(saver).invoke(Command(resume=True), cfg)
    except Exception as e:  # connection refused, bad password, ...
        sys.exit(f"FAIL: {type(e).__name__}: {e}\nIs Docker running? Try: docker compose up -d")

    if result.get("approved") is True and result.get("steps") == ["prepare", "finish"]:
        print("OK: Postgres checkpointer works; the paused run resumed after reconnecting.")
    else:
        sys.exit(f"FAIL: unexpected result {result}")


if __name__ == "__main__":
    main()
