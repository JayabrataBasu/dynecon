"""Rebuild models from a serialisable ``build`` description (never from pickled code)."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from typing import Any

from dynecon.core.errors import ValidationError
from dynecon.model import Model
from dynecon.models import available, load

__all__ = ["build_model", "normalise_build", "trust_builder_module"]

TRUST_ENV = (
    "DYNECON_TRUSTED_BUILDERS"  # comma-separated module names; inherited by worker processes
)


def _trusted_modules() -> set[str]:
    return {m.strip() for m in os.environ.get(TRUST_ENV, "").split(",") if m.strip()}


def trust_builder_module(module: str) -> None:
    """Allow ``"module:function"`` builds from ``module`` (and its submodules) in this process and
    in worker processes it starts. Reloading a saved run imports the builder named in its
    ``config.json``, so only trust modules you wrote or reviewed.

    Economics note:
    A saved run is re-executed from its description, so the description must not be able to
    start arbitrary code; trusting a module is the researcher's explicit statement that its
    builders are their own.
    """
    if not isinstance(module, str) or not all(p.isidentifier() for p in module.strip().split(".")):
        raise ValidationError(f"module must be a dotted module name, got {module!r}")
    os.environ[TRUST_ENV] = ",".join(sorted(_trusted_modules() | {module.strip()}))


def _is_trusted(module: str) -> bool:
    if module == "dynecon" or module.startswith("dynecon."):
        return True
    return any(module == t or module.startswith(t + ".") for t in _trusted_modules())


def normalise_build(build: Any) -> tuple[str, dict[str, Any]]:
    """``"name"`` or ``("name", {overrides})`` -> ``(name, overrides)``."""
    if isinstance(build, str):
        return build, {}
    if isinstance(build, (tuple, list)) and len(build) == 2 and isinstance(build[0], str):
        if not isinstance(build[1], Mapping):
            raise ValidationError("build overrides must be a mapping")
        return build[0], dict(build[1])
    raise ValidationError("build must be 'name' or ('name', {overrides})")


def build_model(build: Any) -> Model:
    """A built-in model name, or an importable ``"module:function"``, plus keyword overrides."""
    name, overrides = normalise_build(build)
    if name in available():
        return load(name, **overrides)
    if ":" in name:
        module_name, func_name = name.split(":", 1)
        if not _is_trusted(module_name):
            raise ValidationError(
                f"refusing to import builder {name!r}: module {module_name!r} is not trusted. "
                f"Call dynecon.experiment.trust_builder_module({module_name!r}) if you wrote it."
            )
        try:
            func = getattr(importlib.import_module(module_name), func_name)
        except (ImportError, AttributeError) as exc:
            raise ValidationError(f"cannot import model builder {name!r}: {exc}") from exc
        if not callable(func):
            raise ValidationError(f"{name!r} is not callable")
        model = func(**overrides)
        if not isinstance(model, Model):
            raise ValidationError(f"{name!r} must return an dynecon Model")
        return model
    raise ValidationError(f"unknown model {name!r}; available: {available()} or 'module:function'")
