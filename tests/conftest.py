"""Shared fixtures: every test talks to a real server subprocess with its own database."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mcp import StdioServerParameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def server_params(tmp_path: Path) -> StdioServerParameters:
    """Launch parameters for `python -m server.main` using a fresh temporary database."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "server.main"],
        cwd=PROJECT_ROOT,
        env={"SHOP_DB_PATH": str(tmp_path / "shop.db")},
    )
