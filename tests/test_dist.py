"""The base-coefficient draws, against the distribution the model samples."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from tabascal.dist import standard_normal_draw


N = 200_000


def test_each_part_of_a_complex_draw_is_a_standard_normal():
    """Not the circular CN(0, 1), whose parts carry half the variance each."""
    z = np.asarray(standard_normal_draw(random.PRNGKey(0), (N,), dtype=complex))

    assert np.iscomplexobj(z)
    assert np.var(z.real) == pytest.approx(1.0, rel=0.02)
    assert np.var(z.imag) == pytest.approx(1.0, rel=0.02)
    assert np.mean(np.abs(z) ** 2) == pytest.approx(2.0, rel=0.02)
    # Independent parts, as r_base and i_base are.
    assert abs(np.corrcoef(z.real, z.imag)[0, 1]) < 0.01


def test_a_real_draw_is_the_plain_standard_normal():
    key = random.PRNGKey(1)
    x = standard_normal_draw(key, (N,), dtype=float)

    assert not jnp.iscomplexobj(x)
    np.testing.assert_array_equal(np.asarray(x), np.asarray(random.normal(key, (N,))))
