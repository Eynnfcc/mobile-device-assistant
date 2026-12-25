"""Mobile Device Assistant API. Run with: uvicorn app.main:app --reload"""

from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request

from app.data.devices import DEVICE_DOCUMENTS
from app.schema.device import DeviceInfo, ExtractRequest, SearchRequest, SearchResponse
from app.services.extraction import ExtractionError, MissingAPIKeyError, extract_device_info
from app.services.search import HybridSearch
from app.utils.embeddings import load_encoder

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the indexes once at startup so requests stay fast.
    app.state.search = HybridSearch(DEVICE_DOCUMENTS, load_encoder())
    yield


app = FastAPI(title="Mobile Device Assistant", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/devices")
def list_devices() -> list[str]:
    return DEVICE_DOCUMENTS


@app.post("/search")
def search(body: SearchRequest, request: Request) -> SearchResponse:
    results = request.app.state.search.search(body.query, body.top_k)
    return SearchResponse(query=body.query, results=results)


@app.post("/extract")
def extract(body: ExtractRequest) -> DeviceInfo:
    try:
        return extract_device_info(body.text)
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ExtractionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
