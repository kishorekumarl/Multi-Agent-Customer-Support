from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.graph.nodes.verify_identity import get_llm
from src.graph.prompts import ACCESS_CHECK_PROMPT
from src.graph.state import State
from src.schemas.AccessCheck import AccessCheck
from src.utils.logger import get_logger

logger = get_logger(__name__)


def check_access(state: State) -> dict:
    """Decide whether this turn needs the customer's private data, and so verification.

    A verified conversation skips the check. Otherwise the latest message is classified,
    so music questions are answered anonymously and identity is asked for only when the
    customer wants something about their own account.
    """
    if state.get("customer_id") is not None:
        return {}

    human_message = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    if human_message is None:
        return {"needs_account": False}

    # The assistant's last words give a bare reply like "10" its meaning.
    previous = next(
        (m for m in reversed(state["messages"]) if isinstance(m, AIMessage) and m.content), None
    )
    prompt = [SystemMessage(content=ACCESS_CHECK_PROMPT)]
    if previous is not None:
        prompt.append(SystemMessage(content=f"Assistant's previous message: {previous.content}"))
    checker = get_llm().with_structured_output(AccessCheck)
    result: AccessCheck = checker.invoke([*prompt, HumanMessage(content=human_message.content)])
    logger.info("Account access needed: %s", result.needs_account)
    return {"needs_account": result.needs_account}
