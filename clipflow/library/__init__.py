"""The material library (phase 4): what ingestion found in replays and product footage, by product.

    python -m clipflow.library migrate        # create or upgrade the tables (schema `library`)
    python -m clipflow.library find 温润素言    # what the library has for a product
    python -m clipflow.library sentences 温润素言  # its sentences, by topic
    python -m clipflow.library split          # split stretches filed before sentences existed

`store.py` owns the tables; `reader.py` is how Clipflow reads them; `api.py` is the workbench's view.
The `ingest` workflow (workflows/ingest.py) fills it.
"""
import os

from .reader import PostgresLibrary
from .store import MIGRATIONS, AssetIn, LibraryStore, Segment, SentenceRow

__all__ = ["MIGRATIONS", "AssetIn", "LibraryStore", "PostgresLibrary", "Segment", "SentenceRow", "library_schema"]


def library_schema() -> str:
    from ..settings import read_env

    return os.environ.get("LIBRARY_SCHEMA") or read_env().get("LIBRARY_SCHEMA") or "library"
