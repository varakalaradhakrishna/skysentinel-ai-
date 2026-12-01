"""Shared pytest fixtures for SkySentinel AI."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.db_manager import DBManager


@pytest.fixture
def temp_db(tmp_path: Path) -> DBManager:
    """Create a fresh isolated SQLite database for each test."""
    db_file = tmp_path / "test_skysentinel.db"
    return DBManager(db_path=db_file)
