"""Correctness tests for causal ring attention (both naive and zigzag)."""
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from ring_flash_jax.baseline import make_seq_mesh
from ring_flash_jax.causal import (
    ring_attention_causal_naive,
    ring_attention_causal_zigzag,
    zigzag_permutation,
)
from ring_flash_jax.reference import reference_attention


NUM_DEVICES = 8
B, S, H, D = 1, 64, 2, 16


def _make_inputs(seed: int = 42):
    mesh = make_seq_mesh(NUM_DEVICES)
    sharding = NamedSharding(mesh, P(None, "seq", None, None))

    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    q = jax.random.normal(k1, (B, S, H, D), dtype=jnp.float32)
    k = jax.random.normal(k2, (B, S, H, D), dtype=jnp.float32)
    v = jax.random.normal(k3, (B, S, H, D), dtype=jnp.float32)
    return mesh, sharding, q, k, v


def test_naive_causal_matches_reference():
    """Naive contiguous-shard causal ring attention vs dense reference."""
    mesh, sharding, q, k, v = _make_inputs()
    ref_causal = reference_attention(q, k, v, causal=True)

    q_sh = jax.device_put(q, sharding)
    k_sh = jax.device_put(k, sharding)
    v_sh = jax.device_put(v, sharding)
    out_naive = jax.device_get(ring_attention_causal_naive(q_sh, k_sh, v_sh, mesh))

    abs_err = float(jnp.max(jnp.abs(out_naive - ref_causal)))
    assert abs_err < 1e-4, f"Naive causal diverges from reference: {abs_err:.2e}"


def test_zigzag_causal_matches_reference():
    """Zigzag (striped) causal ring attention vs dense reference."""
    mesh, sharding, q, k, v = _make_inputs()
    ref_causal = reference_attention(q, k, v, causal=True)

    perm = zigzag_permutation(S, NUM_DEVICES)
    inv = jnp.argsort(perm)
    q_zz = jax.device_put(q[:, perm], sharding)
    k_zz = jax.device_put(k[:, perm], sharding)
    v_zz = jax.device_put(v[:, perm], sharding)

    out_zz_perm = jax.device_get(
        ring_attention_causal_zigzag(q_zz, k_zz, v_zz, mesh)
    )
    out_zz_natural = out_zz_perm[:, inv]

    abs_err = float(jnp.max(jnp.abs(out_zz_natural - ref_causal)))
    assert abs_err < 1e-4, f"Zigzag causal diverges from reference: {abs_err:.2e}"


def test_zigzag_and_naive_agree():
    """Sanity: zigzag (after un-permuting) should produce the same answer as naive."""
    mesh, sharding, q, k, v = _make_inputs()

    q_sh = jax.device_put(q, sharding)
    k_sh = jax.device_put(k, sharding)
    v_sh = jax.device_put(v, sharding)
    out_naive = jax.device_get(ring_attention_causal_naive(q_sh, k_sh, v_sh, mesh))

    perm = zigzag_permutation(S, NUM_DEVICES)
    inv = jnp.argsort(perm)
    q_zz = jax.device_put(q[:, perm], sharding)
    k_zz = jax.device_put(k[:, perm], sharding)
    v_zz = jax.device_put(v[:, perm], sharding)
    out_zz_natural = jax.device_get(
        ring_attention_causal_zigzag(q_zz, k_zz, v_zz, mesh)
    )[:, inv]

    abs_err = float(jnp.max(jnp.abs(out_zz_natural - out_naive)))
    assert abs_err < 1e-4, f"Naive and zigzag disagree in natural order: {abs_err:.2e}"


def test_zigzag_permutation_is_a_permutation():
    """The returned indices must be a true permutation of [0, S)."""
    perm = zigzag_permutation(S, NUM_DEVICES)
    sorted_perm = jnp.sort(perm)
    expected = jnp.arange(S, dtype=perm.dtype)
    assert jnp.all(sorted_perm == expected), "zigzag_permutation is not a permutation"
