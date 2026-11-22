"""Shared pieces of the Aiyagari and Huggett economies (grid bounds)."""

from __future__ import annotations

from dynecon.core.errors import ValidationError
from dynecon.utils.validation import check_finite

__all__ = ["asset_upper_bound"]


def open_unit(value: float, name: str, *, right_closed: bool = False) -> float:
    """``value`` as a float in ``(0, 1)``, or ``(0, 1]`` with ``right_closed``."""
    v = check_finite(value, name)
    if not (0.0 < v < 1.0 or (right_closed and v == 1.0)):
        interval = "(0, 1]" if right_closed else "(0, 1)"
        raise ValidationError(f"{name} must lie in {interval}, got {value!r}")
    return v


def asset_upper_bound(
    beta: float, r: float, scale: float = 1.0, floor: float = 30.0, cap: float = 400.0
) -> float:
    """Upper asset-grid bound growing as the interest rate approaches ``1/beta - 1``.

    Households' wealth explodes as ``beta (1 + r) -> 1``; a bound proportional to
    ``1 / (1/beta - 1 - r)`` keeps the stationary mass off the top node.
    """
    beta = open_unit(beta, "beta", right_closed=True)
    r = check_finite(r, "r")
    scale = check_finite(scale, "scale", positive=True)
    floor, cap = (
        check_finite(floor, "floor", positive=True),
        check_finite(cap, "cap", positive=True),
    )
    gap = max(1.0 / beta - 1.0 - r, 1e-4)
    return float(min(cap, floor + scale / gap))
