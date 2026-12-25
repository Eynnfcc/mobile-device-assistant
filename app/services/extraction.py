"""Extract structured device details from free text with OpenAI."""

import os

from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from app.prompts.templates import build_extraction_messages
from app.schema.device import DeviceInfo

DEFAULT_MODEL = "gpt-4o-mini"
PLACEHOLDER_KEY = "your_openai_api_key_here"


class MissingAPIKeyError(RuntimeError):
    """OPENAI_API_KEY is unset or still the placeholder."""


class ExtractionError(RuntimeError):
    """The model call failed or returned something unusable."""


def create_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key == PLACEHOLDER_KEY:
        raise MissingAPIKeyError("Set OPENAI_API_KEY in .env to use extraction.")
    return OpenAI(api_key=key, timeout=30)


def extract_device_info(text: str, client: OpenAI | None = None) -> DeviceInfo:
    client = client or create_client()
    try:
        completion = client.chat.completions.create(
            model=os.getenv("MODEL_NAME") or DEFAULT_MODEL,
            messages=build_extraction_messages(text),
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "device_info",
                    "strict": True,
                    "schema": DeviceInfo.model_json_schema(),
                },
            },
        )
    except OpenAIError as exc:
        raise ExtractionError(f"OpenAI request failed ({type(exc).__name__}).") from exc

    content = completion.choices[0].message.content
    if not content:
        raise ExtractionError("The model returned no content.")
    try:
        return DeviceInfo.model_validate_json(content)
    except ValidationError as exc:
        raise ExtractionError("The model returned data in an unexpected format.") from exc
