"""Customer profile/history repository."""

from __future__ import annotations

from typing import Any, Optional


class CustomerProfileRepository:
    """In-memory customer profile store. Keyed by customer_id."""

    def __init__(self) -> None:
        self._profiles: dict[str, dict[str, Any]] = {}

    def get(self, customer_id: str) -> Optional[dict]:
        return self._profiles.get(customer_id)

    def upsert(self, customer_id: str, data: dict) -> None:
        existing = self._profiles.get(customer_id, {})
        existing.update(data)
        self._profiles[customer_id] = existing

    def append_interaction(self, customer_id: str, message: str, response: str) -> None:
        profile = self._profiles.setdefault(customer_id, {"interactions": []})
        profile.setdefault("interactions", []).append({
            "message": message,
            "response": response,
        })
        # Keep only last 20 interactions
        profile["interactions"] = profile["interactions"][-20:]
