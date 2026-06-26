from __future__ import annotations

import operator
import os
import random
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Blog Writer (Router → (Research?) → Orchestrator → Workers → Reducer)
# ============================================================


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)



class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    final: str


# -----------------------------
# 2) LLM
# -----------------------------
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))


def invoke_with_retry(runnable, input_data, max_retries=5, initial_delay=4):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return runnable.invoke(input_data)
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "rate limit" in err_msg or "tpm" in err_msg or "rpm" in err_msg:
                # Add jitter to prevent simultaneous retries from colliding
                sleep_time = delay + random.uniform(0.5, 2.0)
                time.sleep(sleep_time)
                delay *= 2  # Exponential backoff
            else:
                raise e
    return runnable.invoke(input_data)

# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

                Decide whether web research is needed BEFORE planning.

                Modes:
                - closed_book (needs_research=false): evergreen concepts.
                - hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
                - open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

                If needs_research=true:
                - Output 3-10 high-signal, scoped queries.
                - For open_book weekly roundup, include queries reflecting last 7 days.
                """

def router_node(state: State) -> dict:
    decider = llm.with_structured_output(RouterDecision)
    decision = invoke_with_retry(
        decider,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ]
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"

# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    if not os.getenv("TAVILY_API_KEY"):
        return []
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults  # type: ignore
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
        out: List[dict] = []
        for r in results or []:
            out.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or r.get("snippet") or "",
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                }
            )
        return out
    except Exception:
        return []

def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None

RESEARCH_SYSTEM = """You are a research synthesizer.

                    Given raw web search results, produce EvidenceItem objects.

                    Rules:
                    - Only include items with a non-empty url.
                    - Prefer relevant + authoritative sources.
                    - Normalize published_at to ISO YYYY-MM-DD if reliably inferable; else null (do NOT guess).
                    - Keep snippets short.
                    - Deduplicate by URL.
                    """

def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:4]  # Limit to top 4 queries
    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=3))  # Limit to 3 results per query

    if not raw:
        return {"evidence": []}

    # Clean and truncate raw results to fit within Groq's 12,000 TPM limit
    cleaned_raw = []
    for item in raw[:10]:  # Limit to top 10 total results
        cleaned_raw.append({
            "title": item.get("title") or "",
            "url": item.get("url") or "",
            "snippet": (item.get("snippet") or "")[:200],  # Truncate snippet to 200 chars
            "published_at": item.get("published_at")
        })

    extractor = llm.with_structured_output(EvidencePack)
    pack = invoke_with_retry(
        extractor,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of date: {state['as_of']}\n"
                    f"Recency days: {state['recency_days']}\n\n"
                    f"Raw results:\n{cleaned_raw}"
                )
            ),
        ]
    )

    dedup = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        filtered_evidence = []
        for e in evidence:
            published_date = _iso_to_date(e.published_at)
            if published_date and published_date >= cutoff:
                filtered_evidence.append(e)
        evidence = filtered_evidence

    return {"evidence": evidence}

# -----------------------------------------------------------------------
# 5) Orchestrator (Plan)
# -----------------------------------------------------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
                Produce a highly actionable outline for a technical blog post.

                Requirements:
                - 5-9 tasks, each with goal + 3-6 bullets + target_words.
                - Tags are flexible; do not force a fixed taxonomy.

                Grounding:
                - closed_book: evergreen, no evidence dependence.
                - hybrid: use evidence for up-to-date examples; mark those tasks requires_research=True and requires_citations=True.
                - open_book: weekly/news roundup:
                - Set blog_kind="news_roundup"
                - No tutorial content unless requested
                - If evidence is weak, plan should explicitly reflect that (don't invent events).

                Output must match Plan schema.
                """

def orchestrator_node(state: State) -> dict:
    planner = llm.with_structured_output(Plan)
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])

    plan = invoke_with_retry(
        planner,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n\n"
                    f"Evidence:\n{[e.model_dump() for e in evidence][:16]}"
                )
            ),
        ]
    )
    if mode == "open_book":
        plan.blog_kind = "news_roundup"

    return {"plan": plan}

# -----------------------------------------------------------------------
# 6) Fanout
# -----------------------------------------------------------------------

def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]

# -----------------------------------------------------------------------
# 7) Worker
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
                Write ONE section of a technical blog post in Markdown.

                Constraints:
                - Cover ALL bullets in order.
                - Target words ±15%.
                - Output only section markdown starting with "## <Section Title>".

                Scope guard:
                - If blog_kind=="news_roundup", do NOT drift into tutorials (scraping/RSS/how to fetch).
                Focus on events + implications.

                Grounding:
                - If mode=="open_book": do not introduce any specific event/company/model/funding/policy claim unless supported by provided Evidence URLs.
                For each supported claim, attach a Markdown link ([Source](URL)).
                If unsupported, write "Not found in provided sources."
                - If requires_citations==true (hybrid tasks): cite Evidence URLs for external claims.

                Code:
                - If requires_code==true, include at least one minimal snippet.
                """

def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:20]
    )

    response = invoke_with_retry(
        llm,
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {payload['topic']}\n"
                    f"Mode: {payload.get('mode')}\n"
                    f"As-of: {payload.get('as_of')} (recency_days={payload.get('recency_days')})\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY cite these URLs):\n{evidence_text}\n"
                )
            ),
        ]
    )
    section_md = response.content.strip()

    return {"sections": [(task.id, section_md)]}

# ============================================================
# 8) Reducer
# ============================================================
def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def reducer_node(state: State) -> dict:
    plan = state["plan"]

    if plan is None:
        raise ValueError("reducer called without plan.")
    
    sorted_sections = sorted(state["sections"], key=lambda x: x[0])
    ordered_mds = []

    for task_id, section_md in sorted_sections:
        ordered_mds.append(section_md)

    body = "\n\n".join(ordered_mds).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"

    filename = f"{_safe_slug(plan.blog_title)}.md"

    Path(filename).write_text(merged_md, encoding="utf-8")
    
    return {"final": merged_md}


# -----------------------------
# 9) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_node)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
app
