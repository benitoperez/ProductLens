"""LIVE integration smoke tests (real network / real models). Skipped by default.

Run with:  PRODUCTLENS_LIVE_TESTS=1 pytest tests/test_live.py -v
The hosted test additionally needs ANTHROPIC_API_KEY and PRODUCTLENS_LIVE_HOSTED=1 (costs < $0.01).
"""
from __future__ import annotations

import os

import pytest

LIVE = os.getenv("PRODUCTLENS_LIVE_TESTS") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="live tests disabled (set PRODUCTLENS_LIVE_TESTS=1)")


def test_live_google_play_small_fetch():
    from src import config as C
    from src.sources.app_reviews import fetch_google_play

    recs = fetch_google_play(C.APP_BY_ID["snapchat"], pool_size=20, page_size=20, log=lambda s: None)
    assert len(recs) > 0 and all(r["source"] == "google_play" for r in recs)


def test_live_specialized_models():
    from src.models.specialized import Embedder, SentimentClassifier

    clf = SentimentClassifier()
    labels, conf, _ = clf.predict(["I love this update!", "The app crashes constantly."])
    assert labels == ["positive", "negative"]
    emb = Embedder().encode(["login broken", "cannot sign in", "great filters"])
    assert emb.shape[0] == 3 and float(emb[0] @ emb[1]) > float(emb[0] @ emb[2])


def test_live_ollama_structured_output():
    from src.models.llm_base import SENTIMENT_SCHEMA
    from src.models.local_llm import OllamaLLM
    from src.sentiment import SENTIMENT_PROMPT

    llm = OllamaLLM()
    ok, why = llm.available()
    if not ok:
        pytest.skip(why)
    r = llm.complete_json(SENTIMENT_PROMPT, '<review id="r1">Worst update ever, nothing loads.</review>',
                          SENTIMENT_SCHEMA, 100)
    assert r.data["results"][0]["sentiment_label"] == "negative"


@pytest.mark.skipif(not (os.getenv("ANTHROPIC_API_KEY") and os.getenv("PRODUCTLENS_LIVE_HOSTED") == "1"),
                    reason="hosted live test needs ANTHROPIC_API_KEY and PRODUCTLENS_LIVE_HOSTED=1")
def test_live_claude_structured_output():
    from src.models.hosted_llm import ClaudeLLM, SpendGuard
    from src.models.llm_base import SENTIMENT_SCHEMA
    from src.sentiment import SENTIMENT_PROMPT

    llm = ClaudeLLM(guard=SpendGuard(limit_usd=0.05), authorized=True)
    r = llm.complete_json(SENTIMENT_PROMPT, '<review id="r1">Love the new streaks feature!</review>',
                          SENTIMENT_SCHEMA, 200)
    assert r.error is None, r.error
    assert r.data["results"][0]["sentiment_label"] == "positive" and r.input_tokens > 0
