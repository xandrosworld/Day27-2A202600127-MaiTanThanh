"""Exercise 5 - Streamlit approval UI for the HITL PR review agent.

Run with:
    uv run streamlit run app.py
"""

from __future__ import annotations

import asyncio
import html
import uuid
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlparse

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from common.db import db_conn, db_path
from exercises.exercise_4_audit import build_graph


load_dotenv()


st.set_page_config(page_title="HITL PR Review", layout="wide")
st.title("HITL PR Review Agent")


if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "pr_url" not in st.session_state:
    st.session_state.pr_url = ""
if "interrupt_payload" not in st.session_state:
    st.session_state.interrupt_payload = None
if "final" not in st.session_state:
    st.session_state.final = None
if "last_action" not in st.session_state:
    st.session_state.last_action = "Ready"
if "last_query_run" not in st.session_state:
    st.session_state.last_query_run = None


def query_value(name: str) -> str | None:
    value = st.query_params.get(name)
    if isinstance(value, list):
        return value[0] if value else None
    return value


def action_url(**params: str) -> str:
    return "?" + urlencode(params)


def action_link(label: str, **params: str) -> None:
    href = action_url(**params)
    st.markdown(
        f'<a href="{html.escape(href, quote=True)}" target="_self" '
        'style="display:inline-block;padding:0.55rem 0.8rem;border:1px solid #d1d5db;'
        'border-radius:0.4rem;text-decoration:none;color:#111827;margin:0.15rem 0;">'
        f'{html.escape(label)}</a>',
        unsafe_allow_html=True,
    )


def normalize_pr_url(value: str) -> str:
    """Return a GitHub PR URL, unwrapping accidentally nested localhost links."""
    current = (value or "").strip()
    for _ in range(5):
        decoded = unquote(current)
        parsed = urlparse(decoded)
        query = parse_qs(parsed.query)
        nested = query.get("pr", [None])[0]
        if nested:
            current = nested
            continue
        return decoded
    return current


async def recent_sessions() -> list[dict[str, Any]]:
    """Return recent audit sessions for the sidebar."""
    async with db_conn() as conn:
        async with conn.execute(
            """
            SELECT thread_id,
                   pr_url,
                   MIN(timestamp) AS started,
                   MAX(timestamp) AS last_event,
                   CASE
                       WHEN SUM(CASE WHEN risk_level = 'high' THEN 1 ELSE 0 END) > 0 THEN 'high'
                       WHEN SUM(CASE WHEN risk_level = 'med' THEN 1 ELSE 0 END) > 0 THEN 'med'
                       ELSE 'low'
                   END AS worst_risk,
                   COUNT(*) AS events
              FROM audit_events
             GROUP BY thread_id, pr_url
             ORDER BY MAX(timestamp) DESC
             LIMIT 25
            """
        ) as cur:
            rows = await cur.fetchall()
    return [dict(r) for r in rows]


with st.sidebar:
    st.header("Recent sessions")
    try:
        sessions = asyncio.run(recent_sessions())
    except Exception as exc:
        sessions = []
        st.caption(f"Could not load sessions: {exc}")

    if sessions:
        st.dataframe(
            sessions,
            hide_index=True,
            use_container_width=True,
            column_config={
                "thread_id": st.column_config.TextColumn("thread_id", width="small"),
                "pr_url": st.column_config.LinkColumn("pr_url"),
                "worst_risk": st.column_config.TextColumn("risk", width="small"),
                "events": st.column_config.NumberColumn("events", width="small"),
            },
        )
        labels = {
            f"{row['last_event']} | {row['worst_risk']} | {row['thread_id'][:8]}": row
            for row in sessions
        }
        selected = st.selectbox("Load session context", list(labels), index=0)
        if st.button("Load selected session"):
            row = labels[selected]
            st.session_state.thread_id = row["thread_id"]
            st.session_state.pr_url = row["pr_url"]
            st.session_state.interrupt_payload = None
            st.session_state.final = None
            st.rerun()
    else:
        st.caption("No audit sessions yet.")

    if st.session_state.thread_id:
        st.divider()
        st.caption(f"Current thread: `{st.session_state.thread_id}`")
        st.caption(f"Replay: `uv run python -m audit.replay --thread {st.session_state.thread_id}`")


pr_url = normalize_pr_url(st.text_input(
    "PR URL",
    value=query_value("pr") or st.session_state.pr_url,
    placeholder="https://github.com/VinUni-AI20k/PR-Demo/pull/1",
))
submitted = st.button("Run review", type="primary")
action_link("Run review via reload", run="1", pr=pr_url, run_id=str(uuid.uuid4()))
demo1, demo2 = st.columns(2)
with demo1:
    action_link("Run demo PR #1", run="1", pr="https://github.com/VinUni-AI20k/PR-Demo/pull/1", run_id=str(uuid.uuid4()))
with demo2:
    action_link("Run demo PR #2", run="1", pr="https://github.com/VinUni-AI20k/PR-Demo/pull/2", run_id=str(uuid.uuid4()))
st.caption(f"Status: {st.session_state.last_action}")


def render_approval_card(payload: dict) -> dict | None:
    """58-72% bucket: show the LLM review + approve/reject/edit buttons."""
    conf = payload["confidence"]
    st.subheader(f"Approval requested - confidence {conf:.0%}")
    st.caption(payload["confidence_reasoning"])
    st.markdown(payload["summary"])

    comments = payload.get("comments", [])
    if comments:
        st.markdown("**Proposed comments**")
        for c in comments:
            st.markdown(f"- **[{c['severity']}]** `{c['file']}:{c.get('line') or '?'}` - {c['body']}")

    with st.expander("Diff preview", expanded=False):
        st.code(payload.get("diff_preview", ""), language="diff")

    feedback = st.text_area("Feedback (optional)", key="approval_feedback", height=80)
    col1, col2, col3 = st.columns(3)
    if col1.button("Approve", type="primary", use_container_width=True):
        return {"choice": "approve", "feedback": feedback}
    if col2.button("Reject", use_container_width=True):
        return {"choice": "reject", "feedback": feedback}
    if col3.button("Edit", use_container_width=True):
        return {"choice": "edit", "feedback": feedback}
    link1, link2, link3 = st.columns(3)
    resume_params = {
        "thread_id": st.session_state.thread_id or "",
        "pr": st.session_state.pr_url or payload.get("pr_url", ""),
    }
    with link1:
        action_link("Approve via reload", **resume_params, resume_choice="approve", resume_id=str(uuid.uuid4()))
    with link2:
        action_link("Reject via reload", **resume_params, resume_choice="reject", resume_id=str(uuid.uuid4()))
    with link3:
        action_link("Edit via reload", **resume_params, resume_choice="edit", resume_id=str(uuid.uuid4()))
    return None


def render_escalation_card(payload: dict) -> dict | None:
    """<58% bucket: show risk factors + specific reviewer questions."""
    conf = payload["confidence"]
    st.subheader(f"Strong escalation - confidence {conf:.0%}")
    st.caption(payload["confidence_reasoning"])
    if payload.get("risk_factors"):
        st.error("Risks: " + ", ".join(payload["risk_factors"]))
    st.markdown(payload["summary"])

    questions = payload.get("questions") or []
    with st.form("escalation"):
        answers: dict[str, str] = {}
        for idx, question in enumerate(questions):
            answers[question] = st.text_area(
                question,
                key=f"escalation_answer_{idx}",
                height=90,
            ).strip()
        submitted_answers = st.form_submit_button("Submit answers", type="primary")

    if submitted_answers:
        missing = [question for question, answer in answers.items() if not answer]
        if missing:
            st.warning("Please answer every escalation question before resuming.")
            return None
        return answers
    action_link(
        "Submit sample answers via reload",
        thread_id=st.session_state.thread_id or "",
        pr=st.session_state.pr_url or payload.get("pr_url", ""),
        sample_escalation="1",
        resume_id=str(uuid.uuid4()),
    )
    return None


async def run_graph(pr_url: str, thread_id: str, resume_value=None):
    """Invoke the graph once. Returns the final result or an interrupt result."""
    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        app = build_graph(cp)
        cfg = {"configurable": {"thread_id": thread_id}}

        if resume_value is None:
            return await app.ainvoke({"pr_url": pr_url, "thread_id": thread_id}, cfg)
        return await app.ainvoke(Command(resume=resume_value), cfg)


def run_graph_sync(pr_url: str, thread_id: str, resume_value=None) -> dict:
    """Streamlit-friendly wrapper that turns graph errors into UI state."""
    try:
        return asyncio.run(run_graph(pr_url, thread_id, resume_value=resume_value))
    except Exception as exc:
        return {"final_action": "error", "error": str(exc)}


query_resume_choice = query_value("resume_choice")
query_sample_escalation = query_value("sample_escalation") == "1"
query_resume_thread = query_value("thread_id")
query_resume_pr = normalize_pr_url(query_value("pr") or "")
query_resume_id = query_value("resume_id") or ""

if query_resume_thread and query_resume_pr and query_resume_id and st.session_state.get("last_resume_id") != query_resume_id:
    st.session_state.last_resume_id = query_resume_id
    st.session_state.thread_id = query_resume_thread
    st.session_state.pr_url = query_resume_pr
    st.session_state.interrupt_payload = None
    st.session_state.final = None

    if query_resume_choice in {"approve", "reject", "edit"}:
        resume_value = {"choice": query_resume_choice, "feedback": "Resumed via page reload"}
        st.session_state.last_action = f"Resuming with {query_resume_choice}"
    elif query_sample_escalation:
        resume_value = {
            "Reviewer context": (
                "Class demo answer: the reviewer confirms the risky implementation needs "
                "careful review, production-safe security choices, and tests before merge."
            )
        }
        st.session_state.last_action = "Resuming with sample escalation answers"
    else:
        resume_value = None

    if resume_value is not None:
        with st.spinner("Resuming review graph..."):
            result = run_graph_sync(query_resume_pr, query_resume_thread, resume_value=resume_value)
        if "__interrupt__" in result:
            st.session_state.interrupt_payload = result["__interrupt__"][0].value
        else:
            st.session_state.final = result
        st.query_params.clear()
        st.rerun()


query_run = query_value("run") == "1"
query_pr = normalize_pr_url(query_value("pr") or "")
query_run_id = query_value("run_id") or query_pr
if query_run and query_pr and st.session_state.last_query_run != query_run_id:
    pr_url = query_pr
    submitted = True
    st.session_state.last_query_run = query_run_id


if submitted and pr_url:
    st.session_state.pr_url = pr_url
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.interrupt_payload = None
    st.session_state.final = None
    st.session_state.last_action = "Run review clicked"

    with st.spinner("Fetching PR and asking the LLM..."):
        result = run_graph_sync(pr_url, st.session_state.thread_id)
    st.session_state.last_action = "Graph returned"

    if "__interrupt__" in result:
        st.session_state.interrupt_payload = result["__interrupt__"][0].value
    else:
        st.session_state.final = result


payload = st.session_state.interrupt_payload
if payload is not None:
    kind = payload["kind"]
    resume_choice = query_value("resume_choice")
    sample_escalation = query_value("sample_escalation") == "1"
    answer = None

    if kind == "approval_request" and resume_choice in {"approve", "reject", "edit"}:
        answer = {"choice": resume_choice, "feedback": "Resumed via page reload"}
        st.query_params.clear()
    elif kind == "escalation" and sample_escalation:
        answer = {
            question: "Class demo answer: human reviewer confirms this needs careful review before merge."
            for question in payload.get("questions", [])
        }
        st.query_params.clear()

    if kind == "approval_request":
        answer = answer or render_approval_card(payload)
    elif kind == "escalation":
        answer = answer or render_escalation_card(payload)
    else:
        st.error(f"Unknown interrupt kind: {kind}")
        answer = None

    if answer is not None:
        with st.spinner("Resuming review graph..."):
            result = run_graph_sync(
                st.session_state.pr_url,
                st.session_state.thread_id,
                resume_value=answer,
            )
        if "__interrupt__" in result:
            st.session_state.interrupt_payload = result["__interrupt__"][0].value
        else:
            st.session_state.interrupt_payload = None
            st.session_state.final = result
        st.rerun()


if st.session_state.final is not None:
    final = st.session_state.final
    action = final.get("final_action", "?")
    if action == "error":
        st.error(final.get("error", "Unknown error"))
    elif "failed" in action:
        st.error(f"{action} - GitHub comment was not posted")
    elif action.startswith("auto") or action.startswith("committed"):
        st.success(f"{action} - comment posted to {st.session_state.pr_url}")
    elif action == "rejected":
        st.warning("Rejected - no comment posted")
    else:
        st.info(f"final_action = {action}")

    if final.get("analysis"):
        st.markdown("**Final summary**")
        st.markdown(final["analysis"].summary)
        st.caption(f"confidence = {final['analysis'].confidence:.0%}")

    if final.get("posted_comment_body"):
        with st.expander("Posted comment body"):
            st.markdown(final["posted_comment_body"])

    st.caption(
        f"thread_id = {st.session_state.thread_id} | "
        f"replay: `uv run python -m audit.replay --thread {st.session_state.thread_id}`"
    )
