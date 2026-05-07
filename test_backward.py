"""Verify that JAX autodiff through the ring loop produces correct gradients.

This is the "easy" path to a backward pass: just let `jax.grad` differentiate
through the `fori_loop` + `ppermute` + `shard_map`. We compare the resulting
gradients against autodiff through the dense reference implementation.

If this passes, we don't need to write a custom_vjp. Reverse-mode AD through
ppermute is well-supported in JAX (the cotangent of a permutation is the
inverse permutation).
"""
import jax
import jax.numpy as jnp
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from ring_flash_jax.baseline import make_seq_mesh
from ring_flash_jax.causal import (
    ring_attention_causal_zigzag,
    zigzag_permutation,
)
from ring_flash_jax.reference import reference_attention


NUM_DEVICES = 8
B, S, H, D = 1, 64, 2, 8


@pytest.fixture(scope="module")
def setup():
    mesh = make_seq_mesh(NUM_DEVICES)
    sharding = NamedSharding(mesh, P(None, "seq", None, None))

    key = jax.random.PRNGKey(123)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    q = jax.random.normal(k1, (B, S, H, D), dtype=jnp.float32)
    k = jax.random.normal(k2, (B, S, H, D), dtype=jnp.float32)
    v = jax.random.normal(k3, (B, S, H, D), dtype=jnp.float32)
    dout = jax.random.normal(k4, (B, S, H, D), dtype=jnp.float32)

    perm = zigzag_permutation(S, NUM_DEVICES)
    inv = jnp.argsort(perm)
    return mesh, sharding, q, k, v, dout, perm, inv


@pytest.mark.parametrize("argnum,name", [(0, "dQ"), (1, "dK"), (2, "dV")])
def test_zigzag_backward_matches_reference(setup, argnum, name):
    """Each of dQ, dK, dV from autodiff-through-ring must match dense-reference autodiff."""
    mesh, sharding, q, k, v, dout, perm, inv = setup

    def loss_ref(q, k, v):
        return jnp.sum(reference_attention(q, k, v, causal=True) * dout)

    def loss_zigzag(q, k, v):
        q_sh = jax.device_put(q[:, perm], sharding)
        k_sh = jax.device_put(k[:, perm], sharding)
        v_sh = jax.device_put(v[:, perm], sharding)
        out_zz = ring_attention_causal_zigzag(q_sh, k_sh, v_sh, mesh)
        return jnp.sum(out_zz[:, inv] * dout)

    g_ref = jax.grad(loss_ref, argnums=argnum)(q, k, v)
    g_zz = jax.device_get(jax.grad(loss_zigzag, argnums=argnum)(q, k, v))

    abs_err = float(jnp.max(jnp.abs(g_ref - g_zz)))
    rel_err = abs_err / max(float(jnp.max(jnp.abs(g_ref))), 1e-12)
    assert abs_err < 1e-3, (
        f"{name} mismatch: abs={abs_err:.2e} rel={rel_err:.2e}"
    )
