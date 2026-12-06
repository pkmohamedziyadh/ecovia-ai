"""Shared fixtures. Every test uses a throw-away SQLite database."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    """Make sure a model exists (trains once if the repo was freshly cloned)."""
    if not config.MODEL_PATH.exists():
        from ml.train_model import train
        train(save=True, verbose=False)
    return config.MODEL_PATH


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setattr(config, "DB_PATH", path)
    return path


@pytest.fixture
def agent(db_path):
    from agent.agent import EcoviaAgent
    return EcoviaAgent(db_path=db_path)
