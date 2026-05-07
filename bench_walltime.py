"""Total-work CPU timing of naive vs zigzag ring attention.

What this measures
------------------
Total wall-clock for the entire shard_map execution on a single CPU host with
N XLA logical devices. The N "devices" are time-sliced on the same CPU, so we
are effectively timing the sum of per-device work.

Both implementations do the same total amount of work, so on a single CPU we
expect numbers in the same ballpark. They differ slightly due to mask-handling
overhead and zigzag's more complex position math.

What this does NOT measure
--------------------------
The actual TPU/GPU wall-clock advantage of zigzag, which comes from the fact
that the slowest device gates each ring step. For that, see:

    python -m ring_flash_jax.load_analysis

That module reports exactly how much wall-clock improvement zigzag gives at
any (seq_len, num_devices) without running anything.
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from ring_flash_jax import (
    make_seq_mesh,
    ring_attention_causal_naive,
    ring_attention_causal_zigzag,
    zigzag_permutation,
    speedup_summary,
)


def time_fn(fn, n_warmup=2, n_iter=5):
    for _ in range(n_warmup):
        jax.block_until_ready(fn())
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def bench(num_devices: int, seq_len: int, heads: int = 4, head_dim: int = 32):
    mesh = make_seq_mesh(num_devices)
    sharding = NamedSharding(mesh, P(None, "seq", None, None))

    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    shape = (1, seq_len, heads, head_dim)
    q = jax.random.normal(k1, shape, dtype=jnp.float32)
    k = jax.random.normal(k2, shape, dtype=jnp.float32)
    v = jax.random.normal(k3, shape, dtype=jnp.float32)

    perm = zigzag_permutation(seq_len, num_devices)
    q_zz = jax.device_put(q[:, perm], sharding)
    k_zz = jax.device_put(k[:, perm], sharding)
    v_zz = jax.device_put(v[:, perm], sharding)
    q_n = jax.device_put(q, sharding)
    k_n = jax.device_put(k, sharding)
    v_n = jax.device_put(v, sharding)

    naive_t = time_fn(lambda: ring_attention_causal_naive(q_n, k_n, v_n, mesh))
    zigzag_t = time_fn(lambda: ring_attention_causal_zigzag(q_zz, k_zz, v_zz, mesh))

    print(
        f"  seq_len={seq_len:>6,d}  "
        f"naive={naive_t * 1e3:>7.2f} ms  "
        f"zigzag={zigzag_t * 1e3:>7.2f} ms"
    )


if __name__ == "__main__":
    print("Total work CPU timing (8 logical devices)")
    print("=" * 60)
    print("This measures TOTAL work, not per-device wall-clock.")
    print("For predicted TPU wall-clock advantage see:")
    print("  python -m ring_flash_jax.load_analysis")
    print()
    for s in (512, 1024, 2048, 4096):
        bench(num_devices=8, seq_len=s)

    print()
    print("Predicted TPU wall-clock advantage of zigzag over naive:")
    print("=" * 60)
    print(speedup_summary(seq_len=2048, num_devices=8))
    print(speedup_summary(seq_len=4096, num_devices=8))
