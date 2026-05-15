"""Exercise 4 - Structured SQLite audit trail + durable checkpointer.

SQLite stores both LangGraph checkpoints and human-readable audit events in
one local database file (./hitl_audit.db by default).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from rich.console import Console
from rich.panel import Panel

from common.calibration import calibrate_analysis
from common.db import db_path, write_audit_event
from common.github import fetch_pr, post_review_comment
from common.llm import get_llm
from common.schemas import (
    AUTO_APPROVE_THRESHOLD,
    ESCALATE_THRESHOLD,
    AuditEntry,
    PRAnalysis,
    ReviewState,
    risk_level_for,
)


console = Console()
AGENT_ID = "pr-review-agent@v0.1"


async def audit(state: ReviewState, entry: AuditEntry) -> None:
    """Write one structured AuditEntry row to the audit_events table."""
    await write_audit_event(
        thread_id=state["thread_id"],
        pr_url=state["pr_url"],
        entry=entry,
    )


def _reviewer_id() -> str | None:
    return os.environ.get("GITHUB_USER") or None


def _ms_since(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def _route_audit_decision(decision: str) -> str:
    if decision == "auto_approve":
        return "auto"
    if decision == "escalate":
        return "escalate"
    return "pending"


async def node_fetch_pr(state: ReviewState) -> dict:
    console.print("[cyan]-> fetch_pr[/cyan]")
    t0 = time.monotonic()
    with console.status("[dim]Fetching PR from GitHub...[/dim]"):
        pr = fetch_pr(state["pr_url"])
    console.print(f"  [green]OK[/green] {len(pr.files_changed)} files, head {pr.head_sha[:7]}")
    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="fetch_pr",
        confidence=0.0,
        risk_level="med",
        decision="pending",
        reason=f"Fetched {len(pr.files_changed)} files, head={pr.head_sha[:7]}",
        execution_time_ms=_ms_since(t0),
    ))
    return {
        "pr_title": pr.title,
        "pr_author": pr.author,
        "pr_diff": pr.diff,
        "pr_files": pr.files_changed,
        "pr_head_sha": pr.head_sha,
    }


async def node_analyze(state: ReviewState) -> dict:
    console.print("[cyan]-> analyze[/cyan]")
    t0 = time.monotonic()
    llm = get_llm().with_structured_output(PRAnalysis)
    with console.status("[dim]LLM reviewing the diff...[/dim]"):
        a: PRAnalysis = await llm.ainvoke([
            {
                "role": "system",
                "content": (
                    "You are a senior reviewer. Return structured output. "
                    "If confidence is below 60%, populate escalation_questions "
                    "with 2-4 specific, context-rich questions. Lower confidence "
                    "for security, data integrity, migration, testing, or unclear "
                    "production behavior risks."
                ),
            },
            {"role": "user", "content": f"Title: {state['pr_title']}\nDiff:\n{state['pr_diff']}"},
        ])
    a = calibrate_analysis(a, state["pr_diff"], state.get("pr_files"))
    console.print(f"  [green]OK[/green] confidence={a.confidence:.0%}, {len(a.comments)} comment(s)")
    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="analyze",
        confidence=a.confidence,
        risk_level=risk_level_for(a.confidence),
        decision="pending",
        reason=a.confidence_reasoning,
        execution_time_ms=_ms_since(t0),
    ))
    return {"analysis": a}


async def node_route(state: ReviewState) -> dict:
    console.print("[cyan]-> route[/cyan]")
    t0 = time.monotonic()
    c = state["analysis"].confidence
    if c >= AUTO_APPROVE_THRESHOLD:
        decision = "auto_approve"
    elif c < ESCALATE_THRESHOLD:
        decision = "escalate"
    else:
        decision = "human_approval"
    console.print(f"  [green]OK[/green] decision=[bold]{decision}[/bold] (confidence={c:.0%})")
    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="route",
        confidence=c,
        risk_level=risk_level_for(c),
        decision=_route_audit_decision(decision),
        reason=f"Routed to {decision}",
        execution_time_ms=_ms_since(t0),
    ))
    return {"decision": decision}


async def node_human_approval(state: ReviewState) -> dict:
    t0 = time.monotonic()
    a = state["analysis"]
    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="human_approval",
        confidence=a.confidence,
        risk_level=risk_level_for(a.confidence),
        decision="pending",
        reason="Waiting for reviewer approve/reject/edit decision",
        execution_time_ms=_ms_since(t0),
    ))

    resp = interrupt({
        "kind": "approval_request",
        "pr_url": state["pr_url"],
        "confidence": a.confidence,
        "confidence_reasoning": a.confidence_reasoning,
        "summary": a.summary,
        "comments": [c.model_dump() for c in a.comments],
        "diff_preview": state["pr_diff"][:2000],
    }) or {}

    choice = resp.get("choice") or "reject"
    feedback = resp.get("feedback") or ""
    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="human_approval",
        confidence=a.confidence,
        risk_level=risk_level_for(a.confidence),
        reviewer_id=_reviewer_id(),
        decision=choice,
        reason=feedback or f"Reviewer selected {choice}",
        execution_time_ms=_ms_since(t0),
    ))
    return {"human_choice": choice, "human_feedback": feedback}


def _render_comment_body(state: ReviewState) -> str:
    a = state["analysis"]
    lines = [f"### Automated review (confidence {a.confidence:.0%})", "", a.summary, ""]
    for c in a.comments:
        lines.append(f"- **[{c.severity}]** `{c.file}:{c.line or '?'}` - {c.body}")
    if state.get("human_feedback"):
        lines.append(f"\n_Reviewer note: {state['human_feedback']}_")
    if state.get("escalation_answers"):
        lines.append("\n_Reviewer answered escalation questions:_")
        for q, ans in state["escalation_answers"].items():
            lines.append(f"> **{q}** {ans}")
    return "\n".join(lines)


def _post(state: ReviewState) -> tuple[str, str]:
    body = _render_comment_body(state)
    try:
        post_review_comment(state["pr_url"], body)
        console.print(f"  [green]OK[/green] posted comment to {state['pr_url']}")
        return "committed", body
    except Exception as e:
        console.print(f"  [red]ERROR[/red] post failed: {e}")
        return "commit_failed", body


async def node_commit(state: ReviewState) -> dict:
    console.print("[cyan]-> commit[/cyan]")
    t0 = time.monotonic()
    a = state["analysis"]
    body: str | None = None

    if state.get("escalation_answers") or state.get("human_choice") == "approve":
        action, body = _post(state)
    else:
        console.print(f"  [yellow]*[/yellow] skipping comment (choice={state.get('human_choice')})")
        action = "rejected"

    if state.get("escalation_answers"):
        decision = "escalate"
    elif state.get("human_choice"):
        decision = state["human_choice"]
    else:
        decision = "pending"

    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="commit",
        confidence=a.confidence,
        risk_level=risk_level_for(a.confidence),
        reviewer_id=_reviewer_id() if state.get("human_choice") or state.get("escalation_answers") else None,
        decision=decision,
        reason=action,
        execution_time_ms=_ms_since(t0),
    ))
    return {"final_action": action, "posted_comment_body": body}


async def node_auto_approve(state: ReviewState) -> dict:
    console.print("[cyan]-> auto_approve[/cyan] [dim]high confidence - posting directly[/dim]")
    t0 = time.monotonic()
    a = state["analysis"]
    action, body = _post(state)
    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="auto_approve",
        confidence=a.confidence,
        risk_level=risk_level_for(a.confidence),
        decision="auto",
        reason=action,
        execution_time_ms=_ms_since(t0),
    ))
    return {"final_action": f"auto_{action}", "posted_comment_body": body}


async def node_escalate(state: ReviewState) -> dict:
    t0 = time.monotonic()
    a = state["analysis"]
    questions = a.escalation_questions or [
        "What is the intended production behavior of this PR?",
        "Are there security, migration, or data compatibility constraints not visible in the diff?",
    ]

    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="escalate",
        confidence=a.confidence,
        risk_level=risk_level_for(a.confidence),
        decision="escalate",
        reason=f"Asked {len(questions)} escalation question(s)",
        execution_time_ms=_ms_since(t0),
    ))

    answers = interrupt({
        "kind": "escalation",
        "pr_url": state["pr_url"],
        "confidence": a.confidence,
        "confidence_reasoning": a.confidence_reasoning,
        "summary": a.summary,
        "risk_factors": a.risk_factors,
        "questions": questions,
    }) or {}

    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="escalate",
        confidence=a.confidence,
        risk_level=risk_level_for(a.confidence),
        reviewer_id=_reviewer_id(),
        decision="escalate",
        reason=f"Reviewer answered {len(answers)} escalation question(s)",
        execution_time_ms=_ms_since(t0),
    ))
    return {"escalation_answers": answers}


async def node_synthesize(state: ReviewState) -> dict:
    console.print("[cyan]-> synthesize[/cyan]")
    t0 = time.monotonic()
    qa = "\n".join(
        f"Q: {question}\nA: {answer}"
        for question, answer in (state.get("escalation_answers") or {}).items()
    )
    initial = state["analysis"].model_dump_json(indent=2)
    llm = get_llm().with_structured_output(PRAnalysis)
    with console.status("[dim]LLM refining review with reviewer answers...[/dim]"):
        refined: PRAnalysis = await llm.ainvoke([
            {
                "role": "system",
                "content": (
                    "Refine the PR review using the reviewer's answers. "
                    "Keep concrete issues, remove uncertainty that the answers resolve, "
                    "and produce a final structured PRAnalysis suitable for posting."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Title: {state['pr_title']}\n\n"
                    f"Diff:\n{state['pr_diff']}\n\n"
                    f"Initial analysis:\n{initial}\n\n"
                    f"Reviewer Q&A:\n{qa}"
                ),
            },
        ])
    refined = calibrate_analysis(refined, state["pr_diff"], state.get("pr_files"))
    console.print(f"  [green]OK[/green] refined confidence={refined.confidence:.0%}")
    await audit(state, AuditEntry(
        agent_id=AGENT_ID,
        action="synthesize",
        confidence=refined.confidence,
        risk_level=risk_level_for(refined.confidence),
        reviewer_id=_reviewer_id(),
        decision="escalate",
        reason=refined.confidence_reasoning,
        execution_time_ms=_ms_since(t0),
    ))
    return {"analysis": refined}


def build_graph(checkpointer):
    g = StateGraph(ReviewState)
    for name, fn in [
        ("fetch_pr", node_fetch_pr),
        ("analyze", node_analyze),
        ("route", node_route),
        ("auto_approve", node_auto_approve),
        ("human_approval", node_human_approval),
        ("commit", node_commit),
        ("escalate", node_escalate),
        ("synthesize", node_synthesize),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "fetch_pr")
    g.add_edge("fetch_pr", "analyze")
    g.add_edge("analyze", "route")
    g.add_conditional_edges(
        "route",
        lambda s: s["decision"],
        {"auto_approve": "auto_approve", "human_approval": "human_approval", "escalate": "escalate"},
    )
    g.add_edge("auto_approve", END)
    g.add_edge("human_approval", "commit")
    g.add_edge("commit", END)
    g.add_edge("escalate", "synthesize")
    g.add_edge("synthesize", "commit")
    return g.compile(checkpointer=checkpointer)


def handle_interrupt(payload: dict):
    kind = payload["kind"]
    if kind == "approval_request":
        console.print(Panel.fit(
            payload["summary"],
            title=f"conf={payload['confidence']:.0%}",
            border_style="green",
        ))
        for c in payload.get("comments", []):
            console.print(f"  [{c['severity']}] {c['file']}:{c.get('line') or '?'} - {c['body']}")
        choice = ""
        while choice not in {"approve", "reject", "edit"}:
            choice = console.input("approve/reject/edit? ").strip().lower()
        feedback = console.input("Feedback: ").strip() if choice != "approve" else ""
        return {"choice": choice, "feedback": feedback}

    if kind == "escalation":
        console.print(Panel.fit(
            payload["summary"],
            title=f"Escalation conf={payload['confidence']:.0%}",
            border_style="yellow",
        ))
        if payload.get("risk_factors"):
            console.print("[bold yellow]Risk factors:[/bold yellow] " + ", ".join(payload["risk_factors"]))
        return {q: console.input(f"Q: {q}\nA: ").strip() for q in payload["questions"]}

    raise ValueError(kind)


async def run(pr_url: str, thread_id: str | None):
    thread_id = thread_id or str(uuid.uuid4())
    console.rule("[bold]Exercise 4 - SQLite audit trail[/bold]")
    console.print(f"[dim]PR: {pr_url}[/dim]")
    console.print(f"[dim]thread_id = {thread_id}[/dim]\n")

    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        app = build_graph(cp)
        cfg = {"configurable": {"thread_id": thread_id}}

        result = await app.ainvoke({"pr_url": pr_url, "thread_id": thread_id}, cfg)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            result = await app.ainvoke(Command(resume=handle_interrupt(payload)), cfg)

        console.rule("Final")
        console.print(f"final_action = {result.get('final_action')}")
        console.print(f"\n[dim]Replay:[/dim] uv run python -m audit.replay --thread {thread_id}")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pr", required=True)
    parser.add_argument("--thread", help="Resume an existing thread")
    args = parser.parse_args()
    asyncio.run(run(args.pr, args.thread))


if __name__ == "__main__":
    main()
