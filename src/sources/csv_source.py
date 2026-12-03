"""Secondary workflow: user-uploaded feedback CSVs."""
from __future__ import annotations

import io

import pandas as pd

from src.data_processing import detect_columns, from_uploaded_csv


def read_uploaded(file_bytes: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode CSV (tried utf-8, utf-8-sig, latin-1).")


def ingest(file_bytes: bytes, product_name: str, mapping: dict | None = None,
           product_category: str = "Unspecified") -> tuple[pd.DataFrame, dict]:
    raw = read_uploaded(file_bytes)
    mapping = mapping or detect_columns(raw)
    return from_uploaded_csv(raw, mapping, product_name, product_category), mapping
