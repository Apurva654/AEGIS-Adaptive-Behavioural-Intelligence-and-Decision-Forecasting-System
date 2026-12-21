"""Small named plugin registry."""

from __future__ import annotations

from typing import Any, TypeVar

T = TypeVar("T")


class Registry:
    """Register and retrieve implementations by stable name."""

    def __init__(self) -> None:
        self._items: dict[str, Any] = {}

    def register(self, name: str, item: T) -> T:
        """Register an item and return it, making decorator use possible."""
        if not name or name in self._items:
            raise ValueError(f"Registry name is empty or already registered: {name!r}")
        self._items[name] = item
        return item

    def get(self, name: str) -> Any:
        """Get a registered item by name."""
        try:
            return self._items[name]
        except KeyError as exc:
            raise KeyError(f"No plugin registered as {name!r}") from exc

    def names(self) -> tuple[str, ...]:
        """Return registered names in insertion order."""
        return tuple(self._items)

