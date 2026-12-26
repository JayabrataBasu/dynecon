"""Built-in canonical models behind a uniform ``available()`` / ``load()`` interface."""

from dynecon.models import (  # noqa: F401
    aiyagari,
    aiyagari_labour,
    brock_mirman,
    capital_tax,
    consumption_savings,
    entrepreneurs,
    household_types,
    huggett,
    life_cycle,
    lucas_tree,
    mccall,
    nk3,
    olg2,
    public_debt,
    rbc,
    search,
)
from dynecon.models.registry import available, load, register

__all__ = ["available", "load", "register"]
