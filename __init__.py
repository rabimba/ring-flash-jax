"""ring-flash-jax: load-balanced ring attention with flash-style fused blocks.


  1. Causal mask handling, with two flavors:
       - `ring_attention_causal_naive`  : contiguous sharding, easy to reason
         about, but ~2x load imbalance under causal masking.
       - `ring_attention_causal_zigzag` : "Striped Attention" interleaving
         that delivers perfect load balance (1.00x) at the cost of an input
         permutation.
  2. `zigzag_permutation` helper to map between natural and device-local
     token ordering.
  3. `load_analysis` module that quantifies, without actually running
     attention, exactly how much wall-clock improvement zigzag buys you.
  4. `pallas_kernel.fused_block_update` — drop-in fused inner block for the
     hot loop, dispatched to a Pallas kernel on TPU/GPU.
  5. Out-of-the-box autodiff support — the backward pass falls out of
     `jax.grad` because every primitive in the loop (`fori_loop`, `ppermute`,
     `shard_map`) is differentiable.

Quickstart
----------
    from jax.sharding import NamedSharding, PartitionSpec as P
    from ring_flash_jax import (
        make_seq_mesh,
        ring_attention_causal_zigzag,
        zigzag_permutation,
    )

    mesh = make_seq_mesh(num_devices=8)
    sharding = NamedSharding(mesh, P(None, "seq", None, None))

    perm = zigzag_permutation(total_seq=S, num_devices=8)
    inv = jnp.argsort(perm)

    q_zz = jax.device_put(q[:, perm], sharding)
    k_zz = jax.device_put(k[:, perm], sharding)
    v_zz = jax.device_put(v[:, perm], sharding)

    out_zz = ring_attention_causal_zigzag(q_zz, k_zz, v_zz, mesh)
    out = out_zz[:, inv]   # back to natural order
"""
from .baseline import make_seq_mesh, ring_attention_baseline
from .causal import (
    ring_attention_causal_naive,
    ring_attention_causal_zigzag,
    zigzag_permutation,
)
from .load_analysis import (
    naive_causal_work,
    zigzag_causal_work,
    speedup_summary,
)
from .pallas_kernel import fused_block_update

__all__ = [
    "make_seq_mesh",
    "ring_attention_baseline",
    "ring_attention_causal_naive",
    "ring_attention_causal_zigzag",
    "zigzag_permutation",
    "naive_causal_work",
    "zigzag_causal_work",
    "speedup_summary",
    "fused_block_update",
]

__version__ = "0.1.0"
