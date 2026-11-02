from functools import lru_cache

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config.settings import settings
from src.graph.prompts import EXTRACTION_PROMPT
from src.graph.state import State
from src.schemas.UserInput import UserInput
from src.tools.customer_lookup import verify_customer
from src.utils.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """Build the extraction model on first use, so importing this module needs no API key."""
    return ChatOpenAI(
        model=settings.model_name,
        temperature=settings.temperature,
        api_key=settings.openai_api_key,
        base_url=settings.openai_api_base,
        max_retries=settings.llm_max_retries,
        timeout=settings.llm_timeout,
    )


def verify_identity(state: State) -> dict:
    """Verify the customer from the latest HumanMessage (plus any identifier given earlier).

    On success, inject the verified customer_id into the state together with a
    SystemMessage. That message is the only way downstream agents receive the
    ID; it is never parsed from free-text user messages. On failure, return no
    update so the route function sends the user to the human-input node.

    A conversation is verified once: if customer_id is already set (every turn after
    the first starts here too), nothing is extracted, so a later message can never
    switch the session to another customer.
    """
    if state.get("customer_id") is not None:
        return {}

    human_message = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    if human_message is None:
        return {}

    extractor = get_llm().with_structured_output(UserInput)
    result: UserInput = extractor.invoke(
        [SystemMessage(content=EXTRACTION_PROMPT), HumanMessage(content=human_message.content)]
    )
    found = {
        kind: value.strip()
        for kind, value in (
            ("customer_id", result.customer_id),
            ("email", result.email),
            ("phone", result.phone),
        )
        if value and value.strip()
    }
    if not found:
        logger.info("No identifier in the message.")
        return {}

    # Identifiers given so far, kept unverified until two different kinds agree on one customer.
    claims = {**state.get("claims", {}), **found}
    if len(claims) < 2:
        logger.info("Waiting for a second identifier.")
        return {"claims": claims}

    cid = verify_customer(claims)
    if cid is None:
        logger.info("Identity verification failed")
        return {"claims": {}, "verify_attempts": state.get("verify_attempts", 0) + 1}

    logger.info("Verified customer %s.", cid)
    return {
        "customer_id": cid,
        "claims": {},
        "messages": [SystemMessage(content=f"Verified customer ID: {cid}")],
    }
