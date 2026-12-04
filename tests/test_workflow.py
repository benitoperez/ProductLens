"""Unit tests for the import -> analyze -> ticket workflow (Apify import, Balanced mode, Jira draft).
Network calls are mocked with httpx.MockTransport."""
from __future__ import annotations

import json

import httpx
import pandas as pd
import pytest

from src.balanced import combine
from src.jira import JiraConfig, create_issue, draft_ticket, suggested_priority, to_adf
from src.sources.apify_source import items_to_frame, parse_dataset_id


def test_parse_dataset_id():
    assert parse_dataset_id("https://console.apify.com/storage/datasets/AbC123xyz9") == "AbC123xyz9"
    assert parse_dataset_id("https://api.apify.com/v2/datasets/AbC123xyz9/items?format=json") == "AbC123xyz9"
    assert parse_dataset_id(" AbC123xyz9 ") == "AbC123xyz9"
    with pytest.raises(ValueError):
        parse_dataset_id("not a dataset!")


def test_items_to_frame_flattens_and_drops_lists():
    df = items_to_frame([{"text": "Love it", "owner": {"username": "x"}, "tags": ["a"]},
                         {"text": "Broken", "owner": {"username": "y"}, "tags": []}])
    assert "owner_username" in df.columns and "tags" not in df.columns
    assert items_to_frame([]).empty


def test_combine_routes_low_confidence_to_claude():
    a = {"predictions": pd.DataFrame({"feedback_id": ["1", "2", "3"], "sentiment_label": ["positive"] * 3,
                                      "confidence": [0.95, 0.5, 0.7], "status": "ok"}),
         "assignments": pd.DataFrame({"feedback_id": ["1", "2", "3"], "theme_id": ["t", "t", "t"]}),
         "themes": [{"theme_id": "t"}], "meta": {}}
    c = {"predictions": pd.DataFrame({"feedback_id": ["1", "2", "3"], "sentiment_label": ["negative"] * 3})}
    out = combine(a, c, threshold=0.8)
    assert out["predictions"]["sentiment_label"].tolist() == ["positive", "negative", "negative"]
    assert out["meta"]["share_to_claude"] == pytest.approx(2 / 3)
    assert a["predictions"]["sentiment_label"].tolist() == ["positive"] * 3  # input untouched


ISSUE = {"theme_name": "Login fails after update", "score": 72.4, "n_reviews": 30, "negativity": 0.9, "rank": 1,
         "keywords": ["login", "update"]}


def test_draft_ticket_contents():
    d = draft_ticket(ISSUE, ["Can't log in since the update"], "Cal AI", "Claude", 300)
    assert d["summary"] == "[Cal AI] Login fails after update"
    assert "30 of 300" in d["description"] and "90%" in d["description"]
    assert '"Can\'t log in since the update"' in d["description"]
    assert d["priority"] == "High"
    assert [suggested_priority(s) for s in (70, 50, 10)] == ["High", "Medium", "Low"]


def test_to_adf_paragraphs_and_bullets():
    doc = to_adf("Intro line.\n\nEvidence\n- one\n- two")
    kinds = [b["type"] for b in doc["content"]]
    assert kinds == ["paragraph", "paragraph", "bulletList"]
    assert len(doc["content"][2]["content"]) == 2


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


CFG = JiraConfig("https://x.atlassian.net", "a@b.c", "tok", "KAN")


def test_create_issue_success_and_payload():
    seen = {}

    def h(req):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers.get("authorization", "")
        return httpx.Response(201, json={"key": "KAN-7"})

    out = create_issue(draft_ticket(ISSUE, [], "Cal AI", "Claude", 300), CFG, _client(h))
    assert out == {"key": "KAN-7", "url": "https://x.atlassian.net/browse/KAN-7"}
    f = seen["body"]["fields"]
    assert f["project"]["key"] == "KAN" and f["priority"]["name"] == "High" and f["description"]["type"] == "doc"
    assert seen["auth"].startswith("Basic ")


def test_create_issue_retries_without_priority():
    calls = []

    def h(req):
        body = json.loads(req.content)
        calls.append(body)
        if "priority" in body["fields"]:
            return httpx.Response(400, json={"errors": {"priority": "Field cannot be set"}})
        return httpx.Response(201, json={"key": "KAN-8"})

    assert create_issue(draft_ticket(ISSUE, [], "A", "B", 10), CFG, _client(h))["key"] == "KAN-8"
    assert len(calls) == 2


def test_create_issue_errors():
    with pytest.raises(PermissionError):
        create_issue({"summary": "s", "description": "d"}, CFG, _client(lambda r: httpx.Response(401)))
    with pytest.raises(RuntimeError):
        create_issue({"summary": "s", "description": "d"}, JiraConfig("", "", "", ""))
