"""Pydantic models shared by the services and the API."""

from pydantic import BaseModel, ConfigDict, Field


class DeviceInfo(BaseModel):
    """Structured details extracted from free text about one device.

    Every field is required but nullable, and extra keys are forbidden, because
    OpenAI's strict structured outputs demand both.
    """

    model_config = ConfigDict(extra="forbid")

    brand: str | None = Field(description="Manufacturer, e.g. Samsung")
    model: str | None = Field(description="Model name without the brand, e.g. Galaxy A54")
    category: str | None = Field(
        description="Market segment if stated or clearly implied, e.g. budget, mid-range, flagship, gaming"
    )
    key_features: list[str] = Field(description="Short feature phrases taken from the text")
    best_for: str | None = Field(description="Main use case, e.g. low light photography")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=20)


class SearchResult(BaseModel):
    document: str
    score: float = Field(description="Fused score; only meaningful for ordering")
    bm25_rank: int | None = Field(description="Keyword rank, or null if no keyword matched")
    semantic_rank: int


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class ExtractRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
