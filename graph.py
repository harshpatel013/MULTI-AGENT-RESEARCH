from typing import TypedDict
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from web_researcher import web_search, researcher, ResearchResult
from rag import doc_search
from langgraph.types import interrupt, Command
import os
import re
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = os.getenv("DB_URI", "postgresql://agent:agent@localhost:5432/research")
pool = ConnectionPool(DB_URI, kwargs={"autocommit": True, "prepare_threshold": 0})
checkpointer = PostgresSaver(pool)
checkpointer.setup()

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


class FactCheck(BaseModel):
    approved: bool = Field(description="True only if every key point is supported by its cited source")
    issues: list[str] = Field(description="Each unsupported or wrong claim, and why. Empty if approved")

class Analysis(BaseModel):
    insights: list[str] = Field(description="2 to 4 deeper insights: patterns, trade-offs, implications")
    gaps: list[str] = Field(description="What the sources don't cover")

fact_checker = llm.with_structured_output(FactCheck, method="json_schema").with_retry(stop_after_attempt=3)
analyst = llm.with_structured_output(Analysis, method="json_schema").with_retry(stop_after_attempt=3)


class State(TypedDict, total=False):
    question: str
    sources_text: str
    research: ResearchResult
    fact_check: FactCheck
    analysis: Analysis
    attempts: int
    report: str
    approved: bool


def researcher_node(state: State) -> dict:
    sources_text = state.get("sources_text")
    if not sources_text:
        docs = doc_search(state["question"])
        web = web_search(state["question"])
        sources_text = docs + "\n\n" + web
    print("=== DOC CHECK ===", "[D1]" in sources_text)

    feedback = ""
    if state.get("fact_check"):
        feedback = "\n\nA fact-checker rejected your last answer. Fix these issues:\n" + \
                   "\n".join(state["fact_check"].issues)

    messages = [
        ("system", "You are a careful research assistant. Use ONLY the given sources. "
                   "There are two kinds: local documents [D1], [D2]... (trusted course material) "
                   "and web results [1], [2]... "
                   "If a [Dn] document is relevant, you MUST use it and cite it as [Dn]. "
                   "Every key point MUST end with a citation like [1] or [D1]. List every cited source."),
        ("human", f"Question: {state['question']}\n\nSources:\n{sources_text}{feedback}"),
    ]
    return {"research": researcher.invoke(messages),
            "sources_text": sources_text,
            "attempts": state.get("attempts", 0) + 1}

def fact_checker_node(state: State) -> dict:
    points = "\n".join(state["research"].key_points)
    messages = [
        ("system", "You are a strict fact-checker. For each key point, check that its [n] source "
                   "actually says it. Reject anything not supported by the source text."),
        ("human", f"Key points:\n{points}\n\nSource texts:\n{state['sources_text']}"),
    ]
    result = fact_checker.invoke(messages)
    print(f"FACT-CHECK (attempt {state['attempts']}): approved={result.approved}")
    for issue in result.issues:
        print("  issue:", issue)
    return {"fact_check": result}

def analyst_node(state: State) -> dict:
    r = state["research"]
    messages = [
        ("system", "You are a research analyst. Go beyond summarising: find patterns, trade-offs and gaps."),
        ("human", f"Question: {state['question']}\n\nVerified findings:\n" + "\n".join(r.key_points)),
    ]
    return {"analysis": analyst.invoke(messages)}

def cited_labels(text: str) -> list[str]:
    """Find every citation label in a text, such as 4 or D1. Also reads [1, D2] and 【4】."""
    labels = []
    for group in re.findall(r"[\[【]\s*(D?\d+(?:\s*,\s*D?\d+)*)\s*[\]】]", text):
        for label in re.split(r"\s*,\s*", group):
            if label not in labels:
                labels.append(label)
    return labels

def build_source_list(report: str, sources_text: str) -> str:
    """List the sources the report cites, with the same labels the researcher saw."""
    found = {}
    for label, title, url in re.findall(r"^\[(D?\d+)\] (.*)\nURL: (.*)$", sources_text, re.MULTILINE):
        found.setdefault(label, title if title == url else f"{title} - {url}")
    lines = [f"- [{label}] {found[label]}" for label in cited_labels(report) if label in found]
    return "\n".join(lines) or "No sources were cited."

def writer_node(state: State) -> dict:
    r, a = state["research"], state["analysis"]
    warnings = ""
    if not state["fact_check"].approved:
        warnings = "\n\nUNVERIFIED (fact-checker rejected these, list them in a '⚠ Unverified claims' section):\n" + \
                   "\n".join(state["fact_check"].issues)
    prompt = (
        "You are a report writer. Write a short markdown report with sections: Summary, "
        "Key Findings, Analysis, Gaps. Copy citations like [4] or [D1] exactly and never renumber them. "
        "Do NOT write a Sources section, it is added afterwards. Use ONLY the material below.\n\n"
        f"Question: {state['question']}\n\nFindings:\n" + "\n".join(r.key_points) +
        "\n\nInsights:\n" + "\n".join(a.insights) +
        "\n\nGaps:\n" + "\n".join(a.gaps) + warnings
    )
    report = llm.invoke(prompt).content
    # The code writes the source list, not the AI, so the labels always match the citations.
    return {"report": report + "\n\n## Sources\n\n" + build_source_list(report, state["sources_text"])}


def route_after_check(state: State) -> str:
    if state["fact_check"].approved:
        return "analyst"
    if state["attempts"] >= 3:
        print("Max retries reached, continuing with best effort.")
        return "analyst"
    return "researcher"

def human_review_node(state: State) -> dict:
    preview = "\n".join(f"{k}: {v}" for k, v in state["research"].model_dump().items())
    answer = interrupt(f"Findings to approve:\n{preview}\n\nApprove? (y/n): ")
    return {"approved": answer.strip().lower() == "y"}

def route_after_review(state: State) -> str:
    return "writer" if state.get("approved") else END

builder = StateGraph(State)
builder.add_node("researcher", researcher_node)
builder.add_node("fact_checker", fact_checker_node)
builder.add_node("analyst", analyst_node)
builder.add_node("human_review", human_review_node)
builder.add_node("writer", writer_node)

builder.add_edge(START, "researcher")
builder.add_edge("researcher", "fact_checker")
builder.add_conditional_edges("fact_checker", route_after_check, ["analyst", "researcher"])
builder.add_edge("analyst", "human_review")
builder.add_conditional_edges("human_review", route_after_review, ["writer", END])
builder.add_edge("writer", END)

app = builder.compile(checkpointer=checkpointer)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "run-1"}}
    q = input("Research question: ")
    result = app.invoke({"question": q}, config)

    if "__interrupt__" in result:
        msg = result["__interrupt__"][0].value
        answer = input(msg)
        result = app.invoke(Command(resume=answer), config)

    if result.get("approved"):
        print(result["report"])
    else:
        print("Report rejected by human. Stopping.")