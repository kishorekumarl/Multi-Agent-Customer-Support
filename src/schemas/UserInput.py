from pydantic import BaseModel, Field


class UserInput(BaseModel):
    """The identifiers (customer ID, email, phone) found in a user's message."""

    customer_id: str | None = Field(
        default=None,
        description="A customer ID: a short whole number, exactly as written, else null.",
    )
    email: str | None = Field(
        default=None, description="Email address exactly as written, else null."
    )
    phone: str | None = Field(
        default=None, description="Phone number exactly as written, else null."
    )
