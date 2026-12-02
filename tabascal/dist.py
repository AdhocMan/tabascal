import math

import numpyro.distributions as dist
import jax.numpy as jnp
import numpyro
from jax import Array, random


def standard_normal(name: str, shape: tuple):

    rv = numpyro.sample(name, dist.Normal(jnp.zeros(shape), jnp.ones(shape)))

    return rv


def standard_normal_draw(key: Array, shape: tuple, dtype=float) -> Array:
    """One draw of the base coefficients the model samples with :func:`standard_normal`.

    A complex latent is fitted as ``r_base + 1j * i_base`` with ``r_base`` and
    ``i_base`` each an independent standard normal, so ``E|z|^2 = 2``.
    ``jax.random.normal(..., dtype=complex)`` is the circular ``CN(0, 1)``
    instead, whose parts are each ``N(0, 1/2)``: used as-is it would start a
    ``sample`` init at ``1/sqrt(2)`` of the prior width. Scaling it by
    ``sqrt(2)`` gives the model's distribution from the same key.
    """
    z = random.normal(key, shape, dtype=dtype)
    if jnp.iscomplexobj(z):
        z = math.sqrt(2.0) * z
    return z
