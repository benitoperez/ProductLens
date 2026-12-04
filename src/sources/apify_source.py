"""Import reviews from an Apify dataset (output of any Apify scraper: Instagram comments,
App Store, Trustpilot, Google Maps, ...). Reads dataset items through the public Apify API.

The token is optional for public datasets. It is passed in a header and never stored or logged.
"""
from __future__ import annotations

import re

import httpx
import pandas as pd

API = "https://api.apify.com/v2/datasets/{id}/items"
_ID = re.compile(r"^[A-Za-z0-9]{8,32}$")
_URL = re.compile(r"datasets/([A-Za-z0-9]{8,32})")


def parse_dataset_id(value: str) -> str:
    """Accept a dataset id, a console URL or an API URL; return the dataset id."""
    value = (value or "").strip()
    m = _URL.search(value)
    if m:
        return m.group(1)
    if _ID.match(value):
        return value
    raise ValueError(f"Not an Apify dataset id or URL: {value!r}")


def fetch_items(dataset_id: str, token: str | None = None, limit: int = 5000, timeout: float = 60.0) -> list[dict]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    params = {"clean": "true", "format": "json", "limit": str(limit)}
    r = httpx.get(API.format(id=dataset_id), params=params, headers=headers, timeout=timeout)
    if r.status_code in (401, 403):
        raise PermissionError("Apify refused the request. Check the API token or the dataset's access settings.")
    if r.status_code == 404:
        raise LookupError(f"Apify dataset {dataset_id} was not found.")
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, list):
        raise ValueError("Unexpected response from Apify (expected a list of items).")
    return data


def items_to_frame(items: list[dict]) -> pd.DataFrame:
    """Flatten nested items so the CSV column matcher can map them (e.g. owner.username -> owner_username)."""
    if not items:
        return pd.DataFrame()
    df = pd.json_normalize(items, sep="_", max_level=1)
    # lists and dicts are not useful as review fields; keep scalars only
    keep = [c for c in df.columns if not df[c].map(lambda v: isinstance(v, (list, dict))).any()]
    return df[keep]
