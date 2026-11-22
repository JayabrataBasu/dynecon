"""Property-based contract: bad input gives a Dynecon error or finite output, never a raw exception
or silent NaN/inf. Targets, strategies and exemptions live in ``fuzz_targets.py``.

Three tests:
* the contract itself, for every target;
* a *reach* test: enough generated examples must run to completion, so a strategy that only produces
  rejected inputs cannot pass vacuously;
* an accounting test: every public function of the library is fuzzed or exempted with a reason.

Examples are derandomised (the same cases every run). ``DYNECON_FUZZ_EXAMPLES`` raises the count and
``DYNECON_FUZZ_SEED`` draws fresh examples instead.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
import pytest
from fuzz_registry import EXEMPT, TARGETS, public_functions
from hypothesis import HealthCheck, given, seed, settings

from dynecon.core.errors import DyneconError

EXAMPLES = int(os.environ.get("DYNECON_FUZZ_EXAMPLES", "300"))
SEED = os.environ.get("DYNECON_FUZZ_SEED")  # unset: the same examples every run


def _float_arrays(x: Any, depth: int = 0) -> list[np.ndarray]:
    """Every float array reachable from a result (tuples, dicts, dataclass or object attributes)."""
    if x is None or depth > 3 or isinstance(x, (str, bytes, bool)):
        return []
    if isinstance(x, (float, int, np.floating, np.integer, np.ndarray)):
        a = np.asarray(x)
        return [a] if a.dtype.kind == "f" else []
    if isinstance(x, dict):
        return [a for v in x.values() for a in _float_arrays(v, depth + 1)]
    if isinstance(x, (tuple, list)):
        return [a for v in x for a in _float_arrays(v, depth + 1)]
    names = list(getattr(x, "__dataclass_fields__", {})) or list(getattr(x, "__dict__", {}))
    # eigenvalue magnitudes are infinite for a model with static equations, by design
    skip = {"model", "spec", "config", "meta", "metadata", "provenance", "household_solution"}
    skip |= {"eigenvalues"}
    return [
        a for n in names if n not in skip for a in _float_arrays(getattr(x, n, None), depth + 1)
    ]


def _run(name: str, examples: int) -> int:
    """Run the target on generated examples; return how many ran to completion (no refusal)."""
    target = TARGETS[name]
    if target.needs is not None:
        pytest.importorskip(target.needs)
    examples = min(examples, target.max_examples or examples)
    completed = 0

    @settings(
        max_examples=examples,
        deadline=None,
        derandomize=SEED is None,
        database=None,
        suppress_health_check=list(HealthCheck),
    )
    @given(target.strategy)
    def run(args: Any) -> None:
        nonlocal completed
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out = target.fn(args)
            except (DyneconError, MemoryError):
                return
        completed += 1
        checked = out if target.keep is None else target.keep(out)
        for a in _float_arrays(checked):
            assert np.all(np.isfinite(a)), f"{name}{args!r} returned non-finite values"

    (run if SEED is None else seed(int(SEED))(run))()
    return completed


@pytest.mark.parametrize("name", sorted(TARGETS))
def test_clear_error_or_finite_output(name: str) -> None:
    _run(name, EXAMPLES)


@pytest.mark.parametrize("name", sorted(TARGETS))
def test_strategy_reaches_valid_inputs(name: str) -> None:
    """A fuzz strategy that never gets past argument validation tests nothing deeper."""
    n = min(150, TARGETS[name].max_examples or 150)
    completed = _run(name, n)
    assert completed >= TARGETS[name].min_valid * n, (
        f"only {completed} of {n} generated examples ran to completion for {name}: "
        "the strategy mostly produces inputs that are refused up front"
    )


def test_every_public_function_is_accounted_for() -> None:
    funcs = public_functions()
    covered = {f for t in TARGETS.values() for f in t.covers}
    missing = sorted(
        qual
        for qual, fn in funcs.items()
        if fn not in covered and qual not in EXEMPT and not qual.startswith("viz.")
    )
    assert not missing, (
        "public functions neither fuzzed (add a target in fuzz_targets.py) nor exempted with a "
        "reason: " + ", ".join(missing)
    )
    stale = sorted(q for q in EXEMPT if q not in funcs)
    assert not stale, f"EXEMPT lists functions that no longer exist: {stale}"
