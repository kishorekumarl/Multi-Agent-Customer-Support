"""Customer identity verification (plain code, deliberately not an LLM tool)."""

from src.tools._common import _BadInput, _parse_id, _query
from src.utils.logger import get_logger
from src.utils.phone import normalize_phone
from src.config.settings import settings
import re

logger = get_logger(__name__)

FACTOR_KINDS = ("customer_id", "email", "phone")


def find_customer_id(kind: str, value: str) -> int | None:
    """Return the CustomerId that one identifier points to, or None.

    Email is matched case-insensitively and phone by digits only, so formatting differences
    don't matter. A phone shared by several customers matches none of them.
    if customer provided only the first haft of the email id example luisg@ or luisg without the domain , request the customer kindly provide the full email address.
    """
    value = (value or "").strip()
    if not value:
        return None
    
    if settings.log_find_customer_id:
        logger.debug("Finding customer ID | identifier_value=%s",
                     kind
                     )
    if not value:
        logger.debug("find_customer_is skipped | empty input")
        return None
    
    
        
    if kind == "email":
        rows = _query(
            "SELECT CustomerId FROM Customer WHERE LOWER(Email) = LOWER(:email)",
            {"email": value},
        )
        result = rows[0]["CustomerId"] if len(rows) == 1 else None
        return result

    if kind == "phone":
        given = normalize_phone(value)
        if not given:
            return None
        rows = _query("SELECT CustomerId, Phone FROM Customer WHERE Phone IS NOT NULL", {})
        matches = [r["CustomerId"] for r in rows if normalize_phone(r["Phone"]) == given]
        result = matches[0] if len(matches) == 1 else None
        return result

    if kind == "customer_id":
        try:
            cid = _parse_id(value.lstrip("#").strip(), "CustomerId")  # "#10" means 10
        except _BadInput:
            return None
        rows = _query("SELECT CustomerId FROM Customer WHERE CustomerId = :id", {"id": cid})
        result = rows[0]["CustomerId"] if rows else None
        return result
    
    if settings.log_find_customer_id:
        logger.debug(
            "find_customer_id completed | type=%s, found=%s",
            kind,
            result is not None,
        )
        

    return None

def is_valid_email(email:str) ->bool:
    pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    return bool(re.fullmatch(pattern,email.strip()))

def is_valid_phone(phone: str) -> bool:
    digits = re.sub(r"\D", "", phone)
    return 10 <= len(digits) <=15

   


def verify_customer(claims: dict[str, str]) -> int | None:
    """Return the CustomerId when at least two different kinds of identifier (customer_id,
    email, phone) all point to the same customer, else None.

    One identifier is never enough: a guessable value such as a customer number must be backed
    by a second detail that belongs to the same account.
    check the Email id is matched case-insensitively and phone by digits only, so formatting differences
    don't matter. A phone shared by several customers matches none of them.
    if customer provided only the first haft of the email id example luisg@ or luisg without the domain , request the customer kindly provide the full email address.
    """
    given = {k: v for k, v in claims.items() if k in FACTOR_KINDS and (v or "").strip()}
    if len(given) < 2:
        return None
    if settings.log_verify_customer:
        logger.debug("verify_customer started | identifier)type=%s",
                     sorted(given.keys()),
                     )
    if "email" in given:
        if not is_valid_email(given["email"]):
            if settings.log_verify_customer:
                logger.debug("verify_customer rejected | invalid email format")
            return None
        if (len(given) < 2):
            logger.debug("verify_customer rejected | insufficient identifiers")
            return None
        
  

    ids = {find_customer_id(kind, value) for kind, value in given.items()}
    if len(ids) == 1 and None not in ids:
        return ids.pop()
    logger.info("Identity verification failed")
    
    if settings.log_verify_customer:
        logger.debug("verify_customer failed | identifiers did not match")
    return None
