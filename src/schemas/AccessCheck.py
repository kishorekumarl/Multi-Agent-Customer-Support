from pydantic import BaseModel, Field


class AccessCheck(BaseModel):
    """Whether a message needs the customer's private account data."""

    needs_account: bool = Field(
        description=(
            "True if the message asks about the customer's own account, invoices, purchases, "
            "billing or support rep, or if it supplies a customer ID, email address or phone "
            "number to identify themselves. False for music catalog questions, greetings and small talk."
        ),
    )
