"""Reference attention implementations.

These are the ground-truth implementations we test our ring attention against.
Single-device, dense attention - simple but slow and memory-hungry. Good enough
for correctness checking on small inputs.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def reference_attention(
    q: jax.Array,  # (B, S, H, D)
    k: jax.Array,  # (B, S, H, D)
    v: jax.Array,  # (B, S, H, D)
    causal: bool = False,
) -> jax.Array:
    """Standard scaled dot-product attention. O(S^2) memory.

    """
    _, _, _, dim = q.shape
    scale = 1.0 / jnp.sqrt(dim).astype(q.dtype)

    # (B, H, S, D) for the matmul
    qh = jnp.transpose(q, (0, 2, 1, 3)) * scale
    kh = jnp.transpose(k, (0, 2, 1, 3))
    vh = jnp.transpose(v, (0, 2, 1, 3))

    # (B, H, S_q, S_k)
    scores = jnp.matmul(qh, jnp.swapaxes(kh, -1, -2))

    if causal:
        s_q, s_k = scores.shape[-2], scores.shape[-1]
        # Standard causal mask: position i can attend to j if j <= i
        i = jnp.arange(s_q)[:, None]
        j = jnp.arange(s_k)[None, :]
        mask = j <= i  # (S_q, S_k)
        scores = jnp.where(mask, scores, jnp.finfo(scores.dtype).min)

    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.matmul(attn, vh)  # (B, H, S, D)
    return jnp.transpose(out, (0, 2, 1, 3))  # back to (B, S, H, D)


def reference_attention_with_permuted_qkv(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    perm: jax.Array,  # (S,) - permutation that was applied to Q, K, V
    causal: bool = False,
) -> jax.Array:
    """Reference attention when Q/K/V have been reordered by `perm`.

    For zigzag/striped sharding we permute the sequence into device-local groups.
    To check correctness against vanilla causal attention, we need to:
      1. Un-permute Q, K, V back to natural order
      2. Run vanilla attention
      3. Re-permute the output

    This way `ring_attention(Q, K, V) == this_function(Q, K, V, perm)` holds
    even though the *physical* token order on each device is non-contiguous.
    """
    inv_perm = jnp.argsort(perm)
    q_natural = q[:, inv_perm]
    k_natural = k[:, inv_perm]
    v_natural = v[:, inv_perm]
    out_natural = reference_attention(q_natural, k_natural, v_natural, causal=causal)
    return out_natural[:, perm]
