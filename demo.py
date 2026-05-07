"""End-to-end demo: forward, backward, and load-balance analysis.

Usage:
    XLA_FLAGS="--xla_force_host_platform_device_count=8" python examples/demo.py

What this prints:
    1. Correctness: ring attention (zigzag) vs reference dense attention.
    2. Backward correctness: gradients via jax.grad through the ring loop.
    3. Load-balance: theoretical speedup of naive vs zigzag at a few sizes.
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from ring_flash_jax import (
    make_seq_mesh,
    ring_attention_causal_zigzag,
    ring_attention_causal_naive,
    zigzag_permutation,
    speedup_summary,
)
from ring_flash_jax.reference import reference_attention


def section(title: str):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    NUM_DEVICES = 8
    B, S, H, D = 1, 128, 4, 16
    mesh = make_seq_mesh(NUM_DEVICES)
    sharding = NamedSharding(mesh, P(None, "seq", None, None))

    section("Setup")
    print(f"  Devices    : {NUM_DEVICES} (CPU-simulated)")
    print(f"  Batch      : {B}")
    print(f"  Seq length : {S}")
    print(f"  Heads      : {H}")
    print(f"  Head dim   : {D}")

    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    q = jax.random.normal(k1, (B, S, H, D), dtype=jnp.float32)
    k = jax.random.normal(k2, (B, S, H, D), dtype=jnp.float32)
    v = jax.random.normal(k3, (B, S, H, D), dtype=jnp.float32)
    dout = jax.random.normal(k4, (B, S, H, D), dtype=jnp.float32)

    # ---------------- Forward correctness ---------------------------------
    section("Forward correctness")
    ref = reference_attention(q, k, v, causal=True)

    perm = zigzag_permutation(S, NUM_DEVICES)
    inv = jnp.argsort(perm)
    q_zz = jax.device_put(q[:, perm], sharding)
    k_zz = jax.device_put(k[:, perm], sharding)
    v_zz = jax.device_put(v[:, perm], sharding)

    q_naive = jax.device_put(q, sharding)
    k_naive = jax.device_put(k, sharding)
    v_naive = jax.device_put(v, sharding)

    out_naive = jax.device_get(
        ring_attention_causal_naive(q_naive, k_naive, v_naive, mesh)
    )
    out_zz = jax.device_get(
        ring_attention_causal_zigzag(q_zz, k_zz, v_zz, mesh)
    )[:, inv]

    err_naive = float(jnp.max(jnp.abs(out_naive - ref)))
    err_zz = float(jnp.max(jnp.abs(out_zz - ref)))
    print(f"  Naive   vs reference: max abs error {err_naive:.2e}")
    print(f"  Zigzag  vs reference: max abs error {err_zz:.2e}")
    assert err_naive < 1e-4 and err_zz < 1e-4

    # ---------------- Backward correctness --------------------------------
    section("Backward correctness (jax.grad through the ring)")

    def loss_ref(q, k, v):
        return jnp.sum(reference_attention(q, k, v, causal=True) * dout)

    def loss_zz(q, k, v):
        q_z = jax.device_put(q[:, perm], sharding)
        k_z = jax.device_put(k[:, perm], sharding)
        v_z = jax.device_put(v[:, perm], sharding)
        out_z = ring_attention_causal_zigzag(q_z, k_z, v_z, mesh)
        return jnp.sum(out_z[:, inv] * dout)

    grads_ref = jax.grad(loss_ref, argnums=(0, 1, 2))(q, k, v)
    grads_zz = jax.grad(loss_zz, argnums=(0, 1, 2))(q, k, v)
    grads_zz = jax.device_get(grads_zz)

    for name, ref_g, zz_g in zip(("dQ", "dK", "dV"), grads_ref, grads_zz):
        err = float(jnp.max(jnp.abs(ref_g - zz_g)))
        print(f"  {name}: max abs error {err:.2e}")
        assert err < 1e-3, f"{name} mismatch"

    # ---------------- Load-balance theory ---------------------------------
    section("Load-balance analysis (theoretical, no benchmark needed)")
    for n in (8, 16, 32, 64):
        # Use a sequence length that is realistic for that scale.
        seq = max(1024, n * 128)
        # Round up to multiple of 2*n for zigzag.
        if seq % (2 * n):
            seq = ((seq // (2 * n)) + 1) * (2 * n)
        print(speedup_summary(seq_len=seq, num_devices=n))


if __name__ == "__main__":
    main()
