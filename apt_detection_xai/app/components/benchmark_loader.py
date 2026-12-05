"""Shared helpers for loading multi-attack and multi-model XAI results safely."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import streamlit as st

from app.components.service_client import BackendClient


def load_benchmark_catalog_and_cache(
    client: BackendClient,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load attack & model catalog and populate session cache for any precomputed attacks."""
    catalog = client.get_benchmark_catalog()
    attacks = catalog.get("attacks", [])
    models = catalog.get("models", [])
    cache_mem = st.session_state.setdefault("benchmark_cache", {})

    for a in attacks:
        ak = a["key"]
        if ak not in cache_mem and a.get("cached_available"):
            cache_mem[ak] = client.get_benchmark_results(ak)

    if not cache_mem and attacks:
        first_key = attacks[0]["key"]
        cache_mem[first_key] = client.get_benchmark_results(first_key)

    return attacks, models, cache_mem
