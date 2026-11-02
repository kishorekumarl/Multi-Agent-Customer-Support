"""Chat logic for the UI, kept free of Gradio so it can be tested without a browser."""

import time
import uuid
from dataclasses import dataclass

import openai
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

GREETING = (
    "Hi! I'm the music store support assistant. Ask me about our music catalog any time. "
    "For your invoices and purchases I'll ask you to confirm it's you with two of: your Customer ID, email or phone number."
)
ERROR_REPLY = "Sorry, something went wrong on my side. Please try again in a moment."
UNAVAILABLE_REPLY = (
    "The assistant is temporarily unavailable. Please try again in a few minutes. "
    "Nothing you asked has been lost."
)

# Model-service failures that are still failing after the client's own retries.
SERVICE_ERRORS = (
    openai.APIConnectionError,  # includes timeouts
    openai.RateLimitError,
    openai.InternalServerError,
    openai.AuthenticationError,  # a bad or revoked key is an operator problem, not the customer's
)


def is_service_error(error: BaseException) -> bool:
    return isinstance(error, SERVICE_ERRORS)

# What the status line says once each graph node has finished (i.e. what runs next).
NEXT_STEP = {
    "verify_info": "Loading your preferences...",
    "load_memory": "Finding an answer...",
    "supervisor": "Saving your preferences...",
}


@dataclass
class TurnResult:
    reply: str
    waiting: bool  # True when the graph is paused, waiting for the customer's next message
    seconds: float


def new_thread_id() -> str:
    """One per browser session; the checkpointer keeps each thread's history separate."""
    return str(uuid.uuid4())


def graph_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


# --- status line -----------------------------------------------------------------


def status_idle() -> str:
    return "Ready"


def status_processing(step: str = "Processing...") -> str:
    return f"⏳ **{step}**"


def status_success(seconds: float) -> str:
    return f"✅ **Done** in {seconds:.1f}s"


def status_waiting() -> str:
    return "🔐 **Waiting for your input**"


def status_error() -> str:
    return "⚠️ **Error** - something went wrong, please try again"


def status_unavailable() -> str:
    return "⚠️ **Service unavailable** - please try again in a few minutes"


# --- running a turn --------------------------------------------------------------


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(p if isinstance(p, str) else p.get("text", "") for p in content)


def last_ai_text(messages) -> str:
    """The most recent assistant message that has text (tool-call turns have none)."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) and _text(message).strip():
            return _text(message).strip()
    return ""


def stream_turn(graph, thread_id: str, text: str):
    """Run one customer message through the graph.

    Yields ("progress", status_text) as graph nodes finish, then one
    ("final", TurnResult). If the graph is paused at an interrupt (waiting for the
    customer to answer), the message resumes it; otherwise it starts a new run.
    """
    config = graph_config(thread_id)
    started = time.perf_counter()

    # Paused means waiting on an interrupt. A run that crashed (e.g. the model was down) also
    # leaves `next` set, but there is no interrupt to resume, so the new message starts a fresh run.
    paused = any(task.interrupts for task in graph.get_state(config).tasks)
    payload = Command(resume=text) if paused else {"messages": [HumanMessage(content=text)]}

    for update in graph.stream(payload, config, stream_mode="updates"):
        for node in update:
            if node in NEXT_STEP:
                yield ("progress", status_processing(NEXT_STEP[node]))

    snapshot = graph.get_state(config)
    waiting = any(task.interrupts for task in snapshot.tasks)
    if waiting:
        reply = str(snapshot.tasks[0].interrupts[0].value)
    else:
        reply = last_ai_text(snapshot.values.get("messages", []))
    yield ("final", TurnResult(reply or ERROR_REPLY, waiting, time.perf_counter() - started))
