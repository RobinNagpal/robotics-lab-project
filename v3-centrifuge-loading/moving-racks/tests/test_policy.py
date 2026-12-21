"""The NumPy runner (insertion/policy.py) gives the same actions as Brax's own inference."""

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from insertion import core
from insertion.policy import Policy, export
from insertion.train import CRITIC_LAYERS, POLICY_LAYERS


def test_numpy_policy_matches_brax(tmp_path):
    sizes = {"state": (core.OBS_SIZE,), "privileged_state": (core.OBS_SIZE + core.PRIVILEGED_EXTRA,)}
    nets = ppo_networks.make_ppo_networks(
        sizes,
        core.ACTION_SIZE,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=POLICY_LAYERS,
        value_hidden_layer_sizes=CRITIC_LAYERS,
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )
    k = jax.random.split(jax.random.PRNGKey(0), 6)
    norm = running_statistics.init_state({n: jax.ShapeDtypeStruct(s, jnp.float32) for n, s in sizes.items()})
    norm = norm.replace(
        mean={n: jax.random.normal(k[0], s) for n, s in sizes.items()},
        std={n: 0.5 + jax.random.uniform(k[1], s) for n, s in sizes.items()},
    )
    params = (norm, nets.policy_network.init(k[2]), nets.value_network.init(k[3]))
    infer = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    obs = 2.0 * jax.random.normal(k[4], (64, core.OBS_SIZE))
    priv = jax.random.normal(k[5], (64, core.OBS_SIZE + core.PRIVILEGED_EXTRA))
    want, _ = infer({"state": obs, "privileged_state": priv}, k[5])

    export(params, tmp_path / "p.npz", meta={"test": True})
    p = Policy.load(tmp_path / "p.npz")
    got = p(np.asarray(obs))
    assert p.meta == {"test": True}
    np.testing.assert_allclose(got, np.asarray(want), atol=1e-4)
    # And the same runner in jax (as evaluate.py uses it).
    np.testing.assert_allclose(np.asarray(p.act(jnp, obs)), np.asarray(want), atol=1e-4)
