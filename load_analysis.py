"""Quantify the load-balance gap between naive and zigzag causal sharding.

This computes (without actually running any attention) how many (q_pos, k_pos)
pairs survive the causal mask on each device at each ring step, for both
sharding strategies. The numbers it prints are what wall-clock time on a
TPU pod would track exactly when computation dominates: the slowest device
gates the whole step, and the slowest step gates the whole forward pass.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkStats:
    """Pairs-of-tokens work distribution.

    `per_device_total[i]` is the total number of unmasked (q, k) pairs that
    device i is responsible for over the entire ring loop. This is what
    determines wall-clock if every device is fully busy.

    `slowest_device_total` and `mean_device_total` give the imbalance ratio.
    """

    num_devices: int
    seq_len: int
    per_device_total: tuple[int, ...]
    per_device_per_step: tuple[tuple[int, ...], ...]  # [device][step]

    @property
    def total_work(self) -> int:
        return sum(self.per_device_total)

    @property
    def slowest_device_total(self) -> int:
        return max(self.per_device_total)

    @property
    def mean_device_total(self) -> float:
        return self.total_work / self.num_devices

    @property
    def imbalance_ratio(self) -> float:
        """Slowest/mean. 1.0 = perfectly balanced."""
        return self.slowest_device_total / self.mean_device_total

    def report(self, label: str) -> str:
        lines = [f"=== {label} ===",
                 f"Devices: {self.num_devices}, seq_len: {self.seq_len}"]
        lines.append("Per-device work (unmasked QK pairs):")
        for i, w in enumerate(self.per_device_total):
            lines.append(f"  device {i}: {w:>12,d}")
        lines.append(f"Total work : {self.total_work:>12,d}")
        lines.append(f"Slowest    : {self.slowest_device_total:>12,d}")
        lines.append(f"Mean       : {self.mean_device_total:>12,.0f}")
        lines.append(f"Imbalance  : {self.imbalance_ratio:.3f}x (slowest / mean)")
        return "\n".join(lines)


def naive_causal_work(seq_len: int, num_devices: int) -> WorkStats:
    """Naive (contiguous) causal sharding."""
    if seq_len % num_devices != 0:
        raise ValueError("seq_len must be divisible by num_devices")
    L = seq_len // num_devices

    per_step = []
    per_total = []
    for d in range(num_devices):
        steps = []
        for s in range(num_devices):
            owner = (d + s) % num_devices
            # device d's q_pos range:  [d*L, (d+1)*L)
            # held block's k_pos range: [owner*L, (owner+1)*L)
            count = 0
            for qi in range(d * L, (d + 1) * L):
                # number of k positions in [owner*L, (owner+1)*L) with k <= q
                lo = owner * L
                hi = (owner + 1) * L
                # k must be <= qi
                upper = min(hi, qi + 1)
                if upper > lo:
                    count += upper - lo
            steps.append(count)
        per_step.append(tuple(steps))
        per_total.append(sum(steps))

    return WorkStats(
        num_devices=num_devices,
        seq_len=seq_len,
        per_device_total=tuple(per_total),
        per_device_per_step=tuple(per_step),
    )


def zigzag_causal_work(seq_len: int, num_devices: int) -> WorkStats:
    """Zigzag (interleaved) causal sharding."""
    if seq_len % (2 * num_devices) != 0:
        raise ValueError("seq_len must be divisible by 2 * num_devices for zigzag")
    half = seq_len // (2 * num_devices)
    N = num_devices

    def positions(device_idx: int) -> list[int]:
        # front half: device_idx * half + [0..half)
        # back  half: (2N - 1 - device_idx) * half + [0..half)
        front = list(range(device_idx * half, (device_idx + 1) * half))
        back = list(range((2 * N - 1 - device_idx) * half,
                          (2 * N - device_idx) * half))
        return front + back

    per_step = []
    per_total = []
    for d in range(N):
        q_positions = positions(d)
        steps = []
        for s in range(N):
            owner = (d + s) % N
            k_positions = positions(owner)
            count = 0
            for q in q_positions:
                # count k in k_positions with k <= q
                for kk in k_positions:
                    if kk <= q:
                        count += 1
            steps.append(count)
        per_step.append(tuple(steps))
        per_total.append(sum(steps))

    return WorkStats(
        num_devices=num_devices,
        seq_len=seq_len,
        per_device_total=tuple(per_total),
        per_device_per_step=tuple(per_step),
    )


def speedup_summary(seq_len: int, num_devices: int) -> str:
    naive = naive_causal_work(seq_len, num_devices)
    zigzag = zigzag_causal_work(seq_len, num_devices)
    # If a single device did all the work serially: total_work / 1
    # If we shard ideally with N devices: total_work / N (perfect)
    # Actually achieved: total_work / slowest
    serial = naive.total_work
    naive_para = serial / naive.slowest_device_total
    zigzag_para = serial / zigzag.slowest_device_total
    return (
        f"Setup: seq_len={seq_len:,}, devices={num_devices}\n"
        f"  Naive causal  achieved speedup: {naive_para:.2f}x  "
        f"(imbalance {naive.imbalance_ratio:.2f}x)\n"
        f"  Zigzag causal achieved speedup: {zigzag_para:.2f}x  "
        f"(imbalance {zigzag.imbalance_ratio:.2f}x)\n"
        f"  Zigzag/naive ratio : {zigzag_para / naive_para:.2f}x\n"
    )


if __name__ == "__main__":
    for n in (4, 8, 16, 32):
        print(speedup_summary(seq_len=n * 256, num_devices=n))
