from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from src.graph.prompts import FALLBACK_MESSAGE, STEP_UP_MESSAGE, VERIFY_REQUEST_MESSAGE,INCOMPLETE_EMAIL_MESSAGE, INCOMPLETE_PHONE_MESSAGE
from src.graph.state import State
from src.tools.customer_lookup import is_valid_email,is_valid_phone

def human_input(state: State) -> dict:
    """Ask for identity details and add the customer's reply to the history.

    One identifier already given -> ask for a second of a different kind; after a failed
    try -> the neutral "couldn't verify" text; otherwise the first ask.
    """
    claims = state.get("claims", {})
    
    if "email" in claims and not is_valid_email(claims["email"]):
        question = INCOMPLETE_EMAIL_MESSAGE
        
    elif "phone" in claims and not is_valid_phone(claims["phone"]):
        question = INCOMPLETE_PHONE_MESSAGE
    elif claims:
        question = STEP_UP_MESSAGE
    elif state.get("verify_attempts", 0) > 0:
        question = FALLBACK_MESSAGE
    else:
        question = VERIFY_REQUEST_MESSAGE
    reply = interrupt(question)
    return {"messages": [HumanMessage(content=str(reply))]}
