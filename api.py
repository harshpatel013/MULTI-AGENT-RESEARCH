import json
import traceback
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

from graph import app as research_graph

api = FastAPI(title="Research Agents")


class ResearchRequest(BaseModel):
    question: str


class ApproveRequest(BaseModel):
    thread_id: str
    approve: bool


def to_line(event: dict) -> str:
    """Turn one event into one line of JSON. The page reads one line at a time."""
    return json.dumps(event, default=str) + "\n"


def to_dict(obj):
    """Pydantic objects can't go into JSON directly, so turn them into dicts."""
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


def describe(agent: str, update: dict) -> dict:
    """Pick the few details about a finished agent that the page shows."""
    if agent == "researcher":
        return {"findings": len(update["research"].key_points),
                "attempt": update.get("attempts", 1)}
    if agent == "fact_checker":
        check = update["fact_check"]
        return {"approved": check.approved, "issues": check.issues}
    if agent == "analyst":
        return {"insights": len(update["analysis"].insights)}
    return {}


def run_graph(graph_input, config):
    """Run the graph and yield an event each time an agent starts or finishes."""
    try:
        # "tasks" tells us when an agent starts, "updates" tells us what it returned.
        for mode, chunk in research_graph.stream(
            graph_input, config, stream_mode=["tasks", "updates"]
        ):
            if mode == "tasks":
                if "input" in chunk:  # only "start" messages have an input
                    yield to_line({"type": "start", "agent": chunk["name"]})
                continue

            for agent, update in chunk.items():
                if agent != "__interrupt__":
                    yield to_line({"type": "done", "agent": agent,
                                   **describe(agent, update or {})})

        # The stream has ended: the graph is either paused for you, or finished.
        snapshot = research_graph.get_state(config)
        state = snapshot.values
        if "human_review" in snapshot.next:
            yield to_line({"type": "review",
                           "research": to_dict(state["research"]),
                           "fact_check": to_dict(state.get("fact_check")),
                           "analysis": to_dict(state.get("analysis"))})
        elif state.get("approved"):
            yield to_line({"type": "report", "report": state["report"]})
        else:
            yield to_line({"type": "rejected"})

    except Exception as err:
        traceback.print_exc()  # full error goes to `docker compose logs api`
        yield to_line({"type": "error", "message": type(err).__name__})


@api.post("/research")
def start_research(req: ResearchRequest):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    def events():
        yield to_line({"type": "thread", "thread_id": thread_id})
        yield from run_graph({"question": req.question}, config)

    return StreamingResponse(events(), media_type="application/x-ndjson")


@api.post("/approve")
def approve(req: ApproveRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    waiting_for = research_graph.get_state(config).next

    if "human_review" in waiting_for:
        graph_input = Command(resume="y" if req.approve else "n")
    elif "writer" in waiting_for and req.approve:
        graph_input = None  # approved before, but the writer failed: try it again
    else:
        raise HTTPException(409, "This research is not waiting for approval")

    return StreamingResponse(run_graph(graph_input, config),
                             media_type="application/x-ndjson")


@api.get("/")
def home():
    return FileResponse("index.html")
