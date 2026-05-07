"""Baseline ring attention - non-causal, no load-balancing, no fused kernel.

Limitations of this baseline (which the rest of the package addresses):
  1. Non-causal only. Adding a naive causal mask creates severe load imbalance.
  2. The inner block uses unfused matmuls -> the (L_local, L_local) score
     matrix is materialized in HBM/VMEM.
  3. Communicates through every step of the ring even when later blocks are
     fully masked out (which they always are for early devices in causal mode).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

# `jax.shard_map` is the current entry point; `jax.experimental.shard_map.shard_map`
# is deprecated in JAX 0.8+. We keep a compatibility shim so this works on both.
try:
    shard_map = jax.shard_map  # type: ignore[attr-defined]
    _SHARD_MAP_KW = "check_vma"
except AttributeError:  # older JAX
    from jax.experimental.shard_map import shard_map  # type: ignore[no-redef]
    _SHARD_MAP_KW = "check_rep"


def make_seq_mesh(num_devices: int) -> Mesh:
    """1D mesh along the sequence axis, named 'seq'."""
    devices = jax.devices()[:num_devices]
    if len(devices) < num_devices:
        raise RuntimeError(
            f"Need {num_devices} devices, found {len(devices)}. "
            "Set XLA_FLAGS=--xla_force_host_platform_device_count=N for CPU testing."
        )
    return Mesh(devices, ("seq",))


def ring_attention_baseline(
    q: jax.Array,  # (B, S, H, D), sharded on axis 1 along 'seq'
    k: jax.Array,
    v: jax.Array,
    mesh: Mesh,
) -> jax.Array:
    """Forward-only ring attention, non-causal, naive inner block.

    Inputs must already be sharded with NamedSharding(mesh, P(None, 'seq', None, None)).
    """
    spec = P(None, "seq", None, None)

    @jax.jit
    def _wrapped(q, k, v):
        def local_ring_forward(q_local, k_local, v_local):
            batch, local_seq, heads, dim = q_local.shape
            # Flash-attention running stats, kept per (B, S_local, H, 1)
            m_i = jnp.full((batch, local_seq, heads, 1), -jnp.inf, dtype=q_local.dtype)
            l_i = jnp.zeros((batch, local_seq, heads, 1), dtype=q_local.dtype)
            out_i = jnp.zeros_like(q_local)

            scale = (1.0 / jnp.sqrt(dim)).astype(q_local.dtype)
            q_scaled = q_local * scale
            axis_size = jax.lax.axis_size("seq")

            def loop_body(step, carry):
                m_i, l_i, out_i, k_cur, v_cur = carry

                # (B, H, S_q, D) x (B, H, D, S_k) -> (B, H, S_q, S_k)
                qh = jnp.transpose(q_scaled, (0, 2, 1, 3))
                kh = jnp.transpose(k_cur, (0, 2, 3, 1))
                scores_h = jnp.matmul(qh, kh)
                # back to (B, S_q, H, S_k)
                scores = jnp.transpose(scores_h, (0, 2, 1, 3))

                m_block = jnp.max(scores, axis=-1, keepdims=True)
                m_new = jnp.maximum(m_i, m_block)

                exp_scores = jnp.exp(scores - m_new)
                l_block = jnp.sum(exp_scores, axis=-1, keepdims=True)

                scale_old = jnp.exp(m_i - m_new)
                l_new = l_i * scale_old + l_block

                # (B, H, S_q, S_k) x (B, H, S_k, D) -> (B, H, S_q, D)
                exp_h = jnp.transpose(exp_scores, (0, 2, 1, 3))
                vh = jnp.transpose(v_cur, (0, 2, 1, 3))
                out_block_h = jnp.matmul(exp_h, vh)
                out_block = jnp.transpose(out_block_h, (0, 2, 1, 3))

                out_new = out_i * scale_old + out_block

                # Pass K/V to the left neighbor
                perm = [(j, (j - 1) % axis_size) for j in range(axis_size)]
                k_next = jax.lax.ppermute(k_cur, axis_name="seq", perm=perm)
                v_next = jax.lax.ppermute(v_cur, axis_name="seq", perm=perm)
                return m_new, l_new, out_new, k_next, v_next

            init = (m_i, l_i, out_i, k_local, v_local)
            _, l_final, out_final, _, _ = jax.lax.fori_loop(
                0, axis_size, loop_body, init
            )
            return out_final / l_final

        kwargs = {_SHARD_MAP_KW: False}
        return shard_map(
            local_ring_forward,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            **kwargs,
        )(q, k, v)

    return _wrapped(q, k, v)
