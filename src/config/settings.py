import os
from pathlib import Path

from dotenv import load_dotenv

# Load <project root>/.env explicitly so it works from any working directory.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

def env_bool(name: str, default: bool=False) -> bool:
    return os.getenv(
        name, str(default)
        ).strip().lower() in ("1", "true", "yes","on")


class Settings:
    """Application settings loaded from environment variables."""

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_api_base: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    model_name: str = os.getenv("MODEL_NAME", "gpt-4o")
    temperature: float = float(os.getenv("TEMPERATURE", "0.0"))
    # Model calls retry transient failures (connection errors, timeouts, 429, 5xx) with
    # exponential backoff, then give up and the chat shows a "service unavailable" message.
    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "3"))
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "30"))

    database_url: str = os.getenv("DATABASE_URL", "sqlite:///:memory:")

    port: int = int(os.getenv("PORT", os.getenv("APP_PORT", "7860")))
    log_level: str = os.getenv("LOG_LEVEL", "DEBUG").upper()
    # Write full tool responses to the log. They can hold customer data (addresses, emails),
    # so turn this off outside local development.
<<<<<<< HEAD
    log_tool_payloads: bool = os.getenv("LOG_TOOL_PAYLOADS", "false").lower() in ("1", "true", "yes")
=======
    log_find_customer_id:bool=env_bool("LOG_FIND_CUSTOMER_ID", False)
    log_verify_customer:bool=env_bool("LOG_VERIFY_CUSTOMER", False)
    log_tool_payloads:bool=env_bool("LOG_TOOL_PAYLOADS", False)
    
>>>>>>> f0f48ef (Fix incomplete email and phone identity validation)


settings = Settings()
