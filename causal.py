"""Causal ring attention.

Two versions in this module:

  - `ring_attention_causal_naive` :  causal mask applied per block; correct,
        but suffers from severe load imbalance. Device 0 ends up doing only
        local-block attention (everything else is in its future and masked
        out), while device N-1 does full work for every ring step. Total work
        is ~N+1 choose 2 blocks, but distributed as 1, 2, 3, ..., N across
        devices. The slowest device determines wall-clock time, so the speedup
        from sharding is roughly 2x instead of N x.

  - `ring_attention_causal_zigzag` :  the "Striped Attention" trick (Brandon
        et al., 2023). Each device holds an interleaved set of token positions
        instead of a contiguous chunk. With the right interleaving pattern the
        per-device work becomes uniform: every device handles exactly the same
        number of (q_pos, k_pos) pairs that survive the causal mask.

Both functions return outputs in a *device-local layout*. For the zigzag
variant that means the per-device output corresponds to a non-contiguous set
of positions in the original sequence; the helper `zigzag_permutation` returns
the permutation so callers can map back to natural order if needed.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

try:
    shard_map = jax.shard_map  # type: ignore[attr-defined]
    _SHARD_MAP_KW = "check_vma"
except AttributeError:
    from jax.experimental.shard_map import shard_map  # type: ignore[no-redef]
    _SHARD_MAP_KW = "check_rep"


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def zigzag_permutation(total_seq: int, num_devices: int) -> jax.Array:
    """Permutation that maps natural token order -> zigzag device-local order.

    For N devices and total length S = 2*N*L, each device holds 2L positions.
    The pattern: device i holds positions {i*L .. (i+1)*L - 1} from the first
    half of the sequence, and {(2N-1-i)*L .. (2N-i)*L - 1} from the second
    half. After this permutation, the array's first axis splits cleanly into
    N contiguous device-local chunks, but each chunk contains tokens drawn
    from both ends of the original sequence.

    The returned array `perm` is such that `x_zigzag = x_natural[perm]`.
    """
    if total_seq % (2 * num_devices) != 0:
        raise ValueError(
            f"Sequence length {total_seq} must be divisible by 2 * num_devices "
            f"({2 * num_devices}) for zigzag sharding."
        )
    chunks_per_device = 2
    chunk_size = total_seq // (chunks_per_device * num_devices)

    # natural-order indices that should end up on device i:
    #   first half:  i * chunk_size                    .. (i+1) * chunk_size - 1
    #   second half: (2*N - 1 - i) * chunk_size        .. (2*N - i) * chunk_size - 1
    indices = []
    for i in range(num_devices):
        start_a = i * chunk_size
        start_b = (2 * num_devices - 1 - i) * chunk_size
        for off in range(chunk_size):
            indices.append(start_a + off)
        for off in range(chunk_size):
            indices.append(start_b + off)
    return jnp.array(indices, dtype=jnp.int32)


# ---------------------------------------------------------------------------
# Naive causal: applies a causal mask per ring step
# ---------------------------------------------------------------------------


def _flash_block_update(
    q_scaled: jax.Array,  # (B, S_q, H, D)
    k_block: jax.Array,  # (B, S_k, H, D)
    v_block: jax.Array,  # (B, S_k, H, D)
    mask: jax.Array | None,  # (S_q, S_k) bool, True = keep
    m_i: jax.Array,  # (B, S_q, H, 1)
    l_i: jax.Array,
    out_i: jax.Array,
):
    """One block step of online (flash) softmax. Pure compute, no comms."""
    # (B, H, S_q, D) x (B, H, D, S_k) -> (B, H, S_q, S_k)
    qh = jnp.transpose(q_scaled, (0, 2, 1, 3))
    kh = jnp.transpose(k_block, (0, 2, 3, 1))
    scores_h = jnp.matmul(qh, kh)
    scores = jnp.transpose(scores_h, (0, 2, 1, 3))  # (B, S_q, H, S_k)

    if mask is not None:
        # broadcast (S_q, S_k) over (B, _, H, _)
        scores = jnp.where(
            mask[None, :, None, :], scores, jnp.finfo(scores.dtype).min
        )

    m_block = jnp.max(scores, axis=-1, keepdims=True)
    # If a row is fully masked, m_block will be -inf. We need to be careful so
    # that the running stats don't go to NaN. Clamp m_block to never exceed
    # m_i; if m_block <= m_i, m_new = m_i and exp(scores - m_new) = 0 for the
    # all-masked rows (which is what we want).
    m_new = jnp.maximum(m_i, m_block)

    exp_scores = jnp.exp(scores - m_new)
    l_block = jnp.sum(exp_scores, axis=-1, keepdims=True)

    scale_old = jnp.exp(m_i - m_new)
    l_new = l_i * scale_old + l_block

    exp_h = jnp.transpose(exp_scores, (0, 2, 1, 3))
    vh = jnp.transpose(v_block, (0, 2, 1, 3))
    out_block_h = jnp.matmul(exp_h, vh)
    out_block = jnp.transpose(out_block_h, (0, 2, 1, 3))

    out_new = out_i * scale_old + out_block
    return m_new, l_new, out_new


def ring_attention_causal_naive(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mesh: Mesh,
) -> jax.Array:
    """Causal ring attention with per-block masking. Load imbalanced.

    Inputs are sharded contiguously along the sequence axis: device i holds
    tokens [i * S/N, (i+1) * S/N). Device i's queries can only attend to keys
    at positions <= (i+1) * S/N - 1, so by the time the K/V blocks rotate
    around, most of the steps for device 0 are no-ops.
    """
    spec = P(None, "seq", None, None)

    @jax.jit
    def _wrapped(q, k, v):
        def local(q_local, k_local, v_local):
            batch, local_seq, heads, dim = q_local.shape
            axis_size = jax.lax.axis_size("seq")
            axis_idx = jax.lax.axis_index("seq")

            scale = (1.0 / jnp.sqrt(dim)).astype(q_local.dtype)
            q_scaled = q_local * scale

            m_i = jnp.full(
                (batch, local_seq, heads, 1), -jnp.inf, dtype=q_local.dtype
            )
            l_i = jnp.zeros((batch, local_seq, heads, 1), dtype=q_local.dtype)
            out_i = jnp.zeros_like(q_local)

            # Local position indices on each device:
            #   q positions = axis_idx*L + arange(L)
            #   k positions on the *currently held* block are similar but the
            #   block-owner's index changes each ring step.
            local_arange = jnp.arange(local_seq, dtype=jnp.int32)
            q_pos = axis_idx * local_seq + local_arange  # (S_q,)

            def loop_body(step, carry):
                m_i, l_i, out_i, k_cur, v_cur = carry
                # Owner of the block we currently hold: started as ourselves,
                # then shifted right as we sent left. After `step` rotations,
                # we hold the block originally owned by (axis_idx + step) % N.
                owner = (axis_idx + step) % axis_size
                k_pos = owner * local_seq + local_arange  # (S_k,)
                # causal mask: q_pos[i] >= k_pos[j]
                mask = q_pos[:, None] >= k_pos[None, :]  # (S_q, S_k)

                m_new, l_new, out_new = _flash_block_update(
                    q_scaled, k_cur, v_cur, mask, m_i, l_i, out_i
                )

                perm = [(j, (j - 1) % axis_size) for j in range(axis_size)]
                k_next = jax.lax.ppermute(k_cur, axis_name="seq", perm=perm)
                v_next = jax.lax.ppermute(v_cur, axis_name="seq", perm=perm)
                return m_new, l_new, out_new, k_next, v_next

            init = (m_i, l_i, out_i, k_local, v_local)
            _, l_f, out_f, _, _ = jax.lax.fori_loop(
                0, axis_size, loop_body, init
            )
            # Avoid div-by-zero on rows that never saw any unmasked key. With
            # contiguous causal sharding this can happen for queries with no
            # keys at all, which is impossible in valid inputs, but we guard
            # anyway for numerical safety.
            return out_f / jnp.maximum(l_f, jnp.finfo(l_f.dtype).tiny)

        kwargs = {_SHARD_MAP_KW: False}
        return shard_map(
            local, mesh=mesh, in_specs=(spec, spec, spec), out_specs=spec, **kwargs
        )(q, k, v)

    return _wrapped(q, k, v)


# ---------------------------------------------------------------------------
# Zigzag (load-balanced) causal
# ---------------------------------------------------------------------------


def ring_attention_causal_zigzag(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mesh: Mesh,
) -> jax.Array:
    """Load-balanced causal ring attention via interleaved sharding.

    Caller responsibility: q/k/v must already be in zigzag layout. Use
    `zigzag_permutation(total_seq, num_devices)` to get the permutation, apply
    it to your inputs along the sequence axis, then shard along 'seq' as
    usual. The returned output is also in zigzag layout; un-permute it to get
    natural order.

    Why this is balanced: each device holds two sub-chunks, one early and one
    late. Combined with the on-the-fly position math below, every device does
    exactly the same number of unmasked (q, k) pairs per ring step, regardless
    of step number.
    """
    spec = P(None, "seq", None, None)

    @jax.jit
    def _wrapped(q, k, v):
        def local(q_local, k_local, v_local):
            batch, local_seq, heads, dim = q_local.shape
            # Each device holds two contiguous halves of size L/2 (in zigzag
            # natural-position space these are non-contiguous, but device-local
            # they live as positions [0, L/2) and [L/2, L)).
            half = local_seq // 2

            axis_size = jax.lax.axis_size("seq")
            axis_idx = jax.lax.axis_index("seq")

            scale = (1.0 / jnp.sqrt(dim)).astype(q_local.dtype)
            q_scaled = q_local * scale

            # Compute the *natural* positions of our local Q tokens:
            #   front half lives at natural offset axis_idx * half
            #   back  half lives at natural offset (2*N - 1 - axis_idx) * half
            arange_h = jnp.arange(half, dtype=jnp.int32)
            q_pos_front = axis_idx * half + arange_h
            q_pos_back = (2 * axis_size - 1 - axis_idx) * half + arange_h
            q_pos = jnp.concatenate([q_pos_front, q_pos_back])  # (S_q,)

            m_i = jnp.full(
                (batch, local_seq, heads, 1), -jnp.inf, dtype=q_local.dtype
            )
            l_i = jnp.zeros((batch, local_seq, heads, 1), dtype=q_local.dtype)
            out_i = jnp.zeros_like(q_local)

            def loop_body(step, carry):
                m_i, l_i, out_i, k_cur, v_cur = carry
                # Owner of the K/V block we currently hold.
                owner = (axis_idx + step) % axis_size
                k_pos_front = owner * half + arange_h
                k_pos_back = (2 * axis_size - 1 - owner) * half + arange_h
                k_pos = jnp.concatenate([k_pos_front, k_pos_back])  # (S_k,)

                mask = q_pos[:, None] >= k_pos[None, :]
                m_new, l_new, out_new = _flash_block_update(
                    q_scaled, k_cur, v_cur, mask, m_i, l_i, out_i
                )

                perm = [(j, (j - 1) % axis_size) for j in range(axis_size)]
                k_next = jax.lax.ppermute(k_cur, axis_name="seq", perm=perm)
                v_next = jax.lax.ppermute(v_cur, axis_name="seq", perm=perm)
                return m_new, l_new, out_new, k_next, v_next

            init = (m_i, l_i, out_i, k_local, v_local)
            _, l_f, out_f, _, _ = jax.lax.fori_loop(
                0, axis_size, loop_body, init
            )
            return out_f / jnp.maximum(l_f, jnp.finfo(l_f.dtype).tiny)

        kwargs = {_SHARD_MAP_KW: False}
        return shard_map(
            local, mesh=mesh, in_specs=(spec, spec, spec), out_specs=spec, **kwargs
        )(q, k, v)

    return _wrapped(q, k, v)
