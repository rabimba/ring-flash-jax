# ring-flash-jax

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Load-balanced ring attention with flash-style fused blocks, written in JAX.



| Feature                                    | Blog post | This package |
| ------------------------------------------ | :-------: | :----------: |
| Non-causal forward                         | ✅        | ✅           |
| Causal forward (any masking)               | ❌        | ✅           |
| Load-balanced causal (zigzag / striped)    | ❌        | ✅           |
| Quantitative load-balance analysis         | ❌        | ✅           |
| Backward pass / autodiff support           | ❌        | ✅           |
| Pallas-fused inner block (TPU/GPU)         | ❌        | ✅           |
| Correctness tests vs dense reference       | ❌        | ✅           |

## Why this matters

Naive causal sequence sharding is severely load-imbalanced. With `N` devices,
the slowest device does roughly `N` units of work while the fastest does `1`.
Wall-clock per layer is gated by the slowest device, so the practical
parallel speedup is closer to `N/2`, not `N`. Doubling the ring doesn't
actually halve the time.

The fix is the **zigzag** (also called *striped*) sharding pattern: each
device holds an interleaved set of token positions instead of a contiguous
chunk. Every device ends up with exactly the same amount of unmasked
attention work per ring step, and the parallel speedup goes back to `N`.

The numbers (from `python -m ring_flash_jax.load_analysis`):

```
Setup: seq_len=2,048, devices=8
  Naive causal  achieved speedup: 4.27x  (imbalance 1.87x)
  Zigzag causal achieved speedup: 8.00x  (imbalance 1.00x)
  Zigzag/naive ratio : 1.87x

Setup: seq_len=8,192, devices=32
  Naive causal  achieved speedup: 16.25x (imbalance 1.97x)
  Zigzag causal achieved speedup: 32.00x (imbalance 1.00x)
  Zigzag/naive ratio : 1.97x
```

At any nontrivial `N`, zigzag is essentially `2x` faster wall-clock than
naive causal sharding — for free, with the same memory and the same total
work, just rearranged.

## Install

```bash
# CPU (default — for development and small-scale testing)
pip install -e .

# TPU (Colab, Cloud TPU, TPU pods)
pip install -e ".[tpu]"

# CUDA / NVIDIA GPU
pip install -e ".[cuda]"

# With test dependencies
pip install -e ".[dev]"
```

A free [Colab notebook](colab_demo.ipynb) runs the whole pipeline on a v2-8 TPU
out of the box; see the blog post for details.

## Quickstart

```python
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from ring_flash_jax import (
    make_seq_mesh,
    ring_attention_causal_zigzag,
    zigzag_permutation,
)

NUM_DEVICES = 8
B, S, H, D = 1, 4096, 8, 128

mesh = make_seq_mesh(NUM_DEVICES)
sharding = NamedSharding(mesh, P(None, "seq", None, None))

# Random inputs; replace with your own activations
key = jax.random.PRNGKey(0)
kq, kk, kv = jax.random.split(key, 3)
q_natural = jax.random.normal(kq, (B, S, H, D), dtype=jnp.bfloat16)
k_natural = jax.random.normal(kk, (B, S, H, D), dtype=jnp.bfloat16)
v_natural = jax.random.normal(kv, (B, S, H, D), dtype=jnp.bfloat16)

# Apply zigzag permutation to inputs, shard along the sequence axis
perm = zigzag_permutation(S, NUM_DEVICES)
inv = jnp.argsort(perm)

q = jax.device_put(q_natural[:, perm], sharding)
k = jax.device_put(k_natural[:, perm], sharding)
v = jax.device_put(v_natural[:, perm], sharding)

out_zz = ring_attention_causal_zigzag(q, k, v, mesh)
out = out_zz[:, inv]   # back to natural token order
```

`jax.grad` works through the whole thing; no `custom_vjp` needed.

## Repository layout

```
ring-flash-jax/
├── ring_flash_jax/
│   ├── __init__.py        # public API
│   ├── reference.py       # dense reference attention (correctness oracle)
│   ├── baseline.py        # non-causal ring attention (no load balancing)
│   ├── causal.py          # naive + zigzag causal ring attention
│   ├── pallas_kernel.py   # fused inner block (TPU/GPU; CPU fallback)
│   └── load_analysis.py   # quantitative load-balance analysis tool
├── tests/
│   ├── test_baseline.py   # baseline correctness vs reference
│   ├── test_causal.py     # naive + zigzag correctness + permutation invariants
│   └── test_backward.py   # gradient correctness vs reference (parametrized)
├── examples/
│   └── demo.py            # full end-to-end forward+backward demo
├── benchmarks/
│   └── bench_walltime.py  # CPU total-work timing (see caveat in file header)
├── colab_demo.ipynb       # Colab TPU v2-8 reproducible pipeline
├── conftest.py            # shared pytest setup (forces 8 XLA devices)
├── pyproject.toml         # package + pytest config
├── LICENSE                # MIT
└── README.md
```

## Running

The test suite uses pytest and runs on CPU with 8 simulated XLA devices
(set automatically via `conftest.py`):

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

To run the end-to-end demo or benchmarks directly:

```bash
XLA_FLAGS="--xla_force_host_platform_device_count=8" python examples/demo.py
XLA_FLAGS="--xla_force_host_platform_device_count=8" python benchmarks/bench_walltime.py
python -m ring_flash_jax.load_analysis
```

The Pallas-fused inner block requires TPU or GPU; on CPU it falls back to
the unfused JAX version automatically, so tests run on any machine.

## Correctness

All implementations are tested against a dense reference (`reference.py`) at
float32 precision. Errors are at the floating-point noise floor:

```
Causal-naive  max abs=4.77e-07
Causal-zigzag max abs=4.77e-07
Backward dQ:  max abs=7.15e-07
Backward dK:  max abs=9.54e-07
Backward dV:  max abs=7.15e-07
```

## How the zigzag math works

For `N` devices and total length `S = 2*N*L`, each device holds `2L`
positions. Device `i` gets:

- positions `[i*L, (i+1)*L)` from the first half of the sequence,
- positions `[(2N-1-i)*L, (2N-i)*L)` from the second half.

After this permutation the array splits cleanly into `N` contiguous
device-local chunks, but each chunk now contains tokens from both ends of
the original sequence. The causal mask, applied between any two such chunks,
covers exactly half of the `(q, k)` pairs no matter which two chunks meet —
which is what gives perfect load balance.

The original *Striped Attention* paper (Brandon et al., 2023,
arXiv:2311.09431) gives the formal analysis.

## What's intentionally not here

- **Custom VJP backward.** Reverse-mode autodiff through `fori_loop` +
  `ppermute` materializes attention intermediates at every step, which costs
  memory. A flash-attention-style ring backward (one extra ring loop +
  recompute) would fix this. For inference and short-context training the
  current autodiff path is correct and works; for very long context training
  you would want the custom backward.
- **Tensor parallelism on heads.** This package only shards the sequence
  axis. Combining with TP along a second mesh axis is straightforward but
  not implemented here.
- **Flash decoding.** This is for prefill / training. Inference decoding
  with one query token per step is a different ring pattern.

## License

MIT.

## Credits

Built on the foundation of:


- *Ring Attention with Blockwise Transformers for Near-Infinite Context*,
  Liu, Zaharia, Abbeel (2023).
- *Striped Attention: Faster Ring Attention for Causal Transformers*,
  Brandon, Nrusimha, Qian, Ankner, Jin, Song, Ragan-Kelley (2023).
- The JAX team's `shard_map` + Pallas tooling.
