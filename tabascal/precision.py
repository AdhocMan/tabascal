"""JAX's numerical precision: the one place it is switched, and put back.

Every command that computes sets the precision before it builds an array --
``tabascal run`` from ``model.precision``, the light-curve extractor and the
satellite search from their own flag -- and the ones that are callable as
functions put it back afterwards. Kept here, apart from the run's
implementation, so a command that only needs the switch does not import the
optimiser, the writers and the orbit stack to get it.
"""

from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Union

from tabascal.schema import RunConfig


def set_precision(config: Union[RunConfig, Mapping[str, Any]]) -> bool:
    """Enable/disable JAX float64 based on ``model.precision``.

    sgp4jax (and potentially other jax-based libraries) call
    jax.config.update("jax_enable_x64", True) at import time, so this toggle must
    run *after* those imports to take effect — single precision has to actively
    disable x64 that they turned on. The x64-setting libraries are imported
    explicitly here so the ordering is preserved even if the module-level imports
    are refactored away. WARNING: any future jax-based dependency that flips
    jax_enable_x64 on import must be imported here, before this update, or single
    precision will silently run as double.

    Also force full-fp32 matmuls. On Ampere+ GPUs JAX defaults f32 matmuls to
    TF32 (~10-bit mantissa), which silently wrecks the visibility/GP linear
    algebra in single precision (reduced chi^2 explodes to ~1e14) while leaving
    CPU and double precision untouched — so it only bites on GPU once x64 is
    genuinely off. "highest" pins true fp32 (and is a no-op under x64).

    Returns the resulting ``jax_enable_x64`` value.
    """
    import jax
    import sgp4jax  # noqa: F401 (enables x64 on import; must precede the toggle)

    if isinstance(config, RunConfig):
        precision = config.model.precision
    else:
        precision = (config.get("model") or {}).get("precision", "single")
    x64 = precision == "double"
    jax.config.update("jax_enable_x64", x64)
    jax.config.update("jax_default_matmul_precision", "highest")
    return x64


def set_named_precision(precision: str) -> bool:
    """:func:`set_precision` from a precision name, ``"single"`` or ``"double"``."""
    return set_precision({"model": {"precision": precision}})


@contextmanager
def restored_precision() -> Iterator[None]:
    """Put both flags :func:`set_precision` touches back as they were on exit.

    ``jax_enable_x64`` is the obvious one; ``jax_default_matmul_precision`` is
    the other, which decides on Ampere+ GPUs whether an f32 matmul is really f32
    or TF32 and would go unnoticed if left flipped. For a command that is
    callable as a function, so a global numerics flag does not follow the
    caller out of it -- including when the command raises.
    """
    import jax

    was_x64 = jax.config.read("jax_enable_x64")
    was_matmul = jax.config.jax_default_matmul_precision
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", was_x64)
        jax.config.update("jax_default_matmul_precision", was_matmul)
