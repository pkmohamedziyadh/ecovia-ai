"""Shared, cached application state."""
from __future__ import annotations

import json

import streamlit as st

import config
from agent.agent import EcoviaAgent

SAMPLE_ITEMS = [
    "Plastic water bottle",
    "Old newspaper",
    "Banana peel",
    "Empty glass jam jar",
    "Old mobile phone with cracked screen",
    "Flattened cardboard box",
    "Greasy pizza box",
    "Used AA batteries",
    "Broken mirror",
    "Coffee grounds and tea bags",
    "Paper coffee cup",
    "Something I found in the garage",
]


@st.cache_resource(show_spinner="Loading the ECOVIA AI model…")
def _cached_agent(db_path: str) -> EcoviaAgent:
    # Trains the model on first launch if no serialized model exists yet.
    return EcoviaAgent(db_path=db_path)


def get_agent() -> EcoviaAgent:
    return _cached_agent(str(config.DB_PATH))


def load_metrics() -> dict | None:
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text())
    return None
