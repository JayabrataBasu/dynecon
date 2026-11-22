"""All fuzz targets (core routines plus model-level pipelines) and the exemptions, in one place."""

from __future__ import annotations

from fuzz_pipelines import EXEMPT_PIPELINES, PIPELINES
from fuzz_targets import EXEMPT as EXEMPT_CORE
from fuzz_targets import TARGETS as CORE
from fuzz_targets import public_functions

TARGETS = {**CORE, **PIPELINES}
EXEMPT = {**EXEMPT_CORE, **EXEMPT_PIPELINES}

__all__ = ["EXEMPT", "TARGETS", "public_functions"]
