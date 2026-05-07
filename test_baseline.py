"""Correctness test for baseline (non-causal) ring attention."""
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from ring_flash_jax.baseline import make_seq_mesh, ring_attention_baseline
from ring_flash_jax.reference import reference_attention


def test_baseline_matches_reference():
    """Non-causal ring attention must match dense reference at fp32 noise floor."""
    NUM_DEVICES = 8
    B, S, H, D = 1, 64, 2, 16  # tiny — keeps CPU runtime fast

    mesh = make_seq_mesh(NUM_DEVICES)
    sharding = NamedSharding(mesh, P(None, "seq", None, None))

    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    q = jax.random.normal(k1, (B, S, H, D), dtype=jnp.float32)
    k = jax.random.normal(k2, (B, S, H, D), dtype=jnp.float32)
    v = jax.random.normal(k3, (B, S, H, D), dtype=jnp.float32)

    q_sh = jax.device_put(q, sharding)
    k_sh = jax.device_put(k, sharding)
    v_sh = jax.device_put(v, sharding)

    ring_out = jax.device_get(ring_attention_baseline(q_sh, k_sh, v_sh, mesh))
    ref_out = reference_attention(q, k, v, causal=False)

    abs_err = float(jnp.max(jnp.abs(ring_out - ref_out)))
    rel_err = abs_err / float(jnp.max(jnp.abs(ref_out)))

    assert abs_err < 1e-4, (
        f"Baseline diverges from reference: abs={abs_err:.2e} rel={rel_err:.2e}"
    )
