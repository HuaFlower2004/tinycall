"""Write Python functions. Get a small local model that calls them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tinycall.calls import Call

if TYPE_CHECKING:
    from tinycall.caller import Answer, Caller, load

__version__ = "0.1.0"
__all__ = ["Answer", "Call", "Caller", "load"]


def __getattr__(name: str) -> Any:
    # torch takes seconds to import, and `tinycall --help` does not need it.
    if name in ("Answer", "Caller", "load"):
        from tinycall import caller

        return getattr(caller, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
