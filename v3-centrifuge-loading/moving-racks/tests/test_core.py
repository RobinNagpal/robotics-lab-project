"""The shared code gives the same answers in NumPy (the v3 run) and JAX (training)."""

import jax
import jax.numpy as jnp
import numpy as np

from insertion import baseline, core
from insertion.env import sample_errors, sample_motion


def test_controller_and_observe_numpy_equals_jax():
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (16, 5))
    push, pinch, wanted, last = (
        rng.normal(0, 2, (16, 3)),
        rng.normal(0, 0.1, (16, 3)),
        rng.normal(0, 0.1, (16, 3)),
        rng.normal(0, 0.02, (16, 3)),
    )
    out_np = core.controller(np, a, push, pinch, wanted, last)
    out_jx = core.controller(
        jnp, jnp.array(a), jnp.array(push), jnp.array(pinch), jnp.array(wanted), jnp.array(last)
    )
    for x, y in zip(out_np, out_jx, strict=True):
        np.testing.assert_allclose(x, np.asarray(y), atol=1e-5)
    args = [rng.normal(0, 1, (16, n)) for n in (3, 3, 3, 3, 3, 2, 2, 5)]
    o_np = core.observe(np, *args)
    o_jx = core.observe(jnp, *[jnp.array(x) for x in args])
    assert o_np.shape == (16, core.OBS_SIZE)
    np.testing.assert_allclose(o_np, np.asarray(o_jx), atol=1e-5)
    np.testing.assert_allclose(baseline.act(np, o_np), np.asarray(baseline.act(jnp, o_jx)), atol=1e-5)


def test_motion_numpy_equals_jax():
    params = core.sample_motion_np(np.random.default_rng(3), 2.0, from_start=True)
    s_np, s_jx = core.motion_start(np), core.motion_start(jnp)
    pj = {k: jnp.array(v) for k, v in params.items()}
    for i in range(200):
        h = 0.09 - i * 0.0005
        s_np = core.motion_step(np, params, s_np, np.array(h))
        s_jx = core.motion_step(jnp, pj, s_jx, jnp.array(h))
    np.testing.assert_allclose(s_np["offset"], np.asarray(s_jx["offset"]), atol=1e-6)
    assert np.linalg.norm(s_np["offset"]) > 0.001  # it moved


def test_samplers_draw_the_same_kinds():
    jm, je = sample_motion(jax.random.PRNGKey(0), 2.0), sample_errors(jax.random.PRNGKey(1))
    nm, ne = (
        core.sample_motion_np(np.random.default_rng(0), 2.0),
        core.sample_errors_np(np.random.default_rng(1)),
    )
    assert set(jm) == set(nm) and set(je) == set(ne)
    for k in jm:
        assert np.shape(jm[k]) == np.shape(nm[k]), k
    for k in je:
        assert np.shape(je[k]) == np.shape(ne[k]), k


def test_let_go_only_near_the_bottom():
    """The fingers ignore "let go" until the tip is within RELEASE_GATE of resting (NumPy and JAX alike)."""
    from insertion.geometry import PINCH_TO_TIP, REST_Z

    heights = np.array([0.08, 0.01, 0.0041, 0.0039, 0.0, -0.001])
    pinch = np.stack([np.zeros(6), np.zeros(6), heights + PINCH_TO_TIP + REST_Z], axis=-1)
    a = np.tile([0.0, 0.0, 0.0, 0.0, 1.0], (6, 1))
    z = np.zeros((6, 3))
    want = [False, False, False, True, True, True]
    assert core.controller(np, a, z, pinch, pinch, z)[3].tolist() == want
    assert np.asarray(core.controller(jnp, *map(jnp.array, (a, z, pinch, pinch, z)))[3]).tolist() == want
    a[:, 4] = 0.4  # under RELEASE_AT: never
    assert not core.controller(np, a, z, pinch, pinch, z)[3].any()
