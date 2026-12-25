"""Offline tests: the embedding model and OpenAI are replaced with fakes."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

import app.main as main
from app.data.devices import DEVICE_DOCUMENTS
from app.services.extraction import ExtractionError, extract_device_info
from app.services.search import HybridSearch
from app.utils.bm25_index import BM25Index

INFO = {
    "brand": "OnePlus",
    "model": "12",
    "category": None,
    "key_features": ["100W fast charging"],
    "best_for": None,
}


def fake_encoder(texts):
    """Unit vectors over a few topics, enough to rank deterministically."""
    topics = ["camera", "charging", "gaming", "budget"]
    vectors = np.array([[1e-3] + [float(t in s.lower()) for t in topics] for s in texts])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def fake_openai(content=None, error=None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    completions = SimpleNamespace(create=create)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions), calls=calls)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "load_encoder", lambda: fake_encoder)
    with TestClient(main.app) as c:
        yield c


def test_bm25_finds_exact_keyword():
    assert "OnePlus 12" in DEVICE_DOCUMENTS[BM25Index(DEVICE_DOCUMENTS).rank("100W charging")[0]]


def test_bm25_ignores_stopwords_and_unknown_words():
    index = BM25Index(DEVICE_DOCUMENTS)
    assert index.rank("what is the best phone") == []
    assert index.rank("zebra") == []


def test_hybrid_ranks_double_match_first():
    top = HybridSearch(DEVICE_DOCUMENTS, fake_encoder).search("gaming", top_k=6)
    assert "ROG" in top[0].document
    assert (top[0].bm25_rank, top[0].semantic_rank) == (1, 1)
    assert [r.score for r in top] == sorted((r.score for r in top), reverse=True)


def test_search_endpoint(client):
    body = client.post("/search", json={"query": "fast charging", "top_k": 2}).json()
    assert len(body["results"]) == 2
    assert "OnePlus" in body["results"][0]["document"]


@pytest.mark.parametrize("payload", [{"query": ""}, {"query": "x", "top_k": 0}, {}])
def test_search_rejects_bad_input(client, payload):
    assert client.post("/search", json=payload).status_code == 422


def test_extraction_parses_reply_and_sends_strict_schema():
    fake = fake_openai(json.dumps(INFO))
    assert extract_device_info("OnePlus 12 ...", client=fake).model_dump() == INFO
    schema = fake.calls[0]["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])


@pytest.mark.parametrize(
    "fake", [fake_openai("not json"), fake_openai(None), fake_openai(error=OpenAIError("x"))]
)
def test_extraction_failures(fake):
    with pytest.raises(ExtractionError):
        extract_device_info("text", client=fake)


@pytest.mark.parametrize("key", ["", "your_openai_api_key_here"])
def test_extract_without_key_returns_503(client, monkeypatch, key):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert client.post("/extract", json={"text": "Pixel 8"}).status_code == 503
