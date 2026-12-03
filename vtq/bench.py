"""Latency / throughput harness.

Inputs are already on the device, so numbers are pure compute: no H2D copy, no
preprocessing. Latency syncs after every iteration; throughput enqueues all
iterations back to back and syncs once, which is how a serving loop actually runs.
"""

import time

import numpy as np
import torch


@torch.inference_mode()
def benchmark(fn, x, iters=200, warmup=None):
    warmup = warmup or max(3, iters // 5)
    cuda = x.is_cuda
    for _ in range(warmup):
        fn(x)
    if cuda:
        torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn(x)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn(x)
            times.append((time.perf_counter() - t0) * 1e3)

    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x)
    if cuda:
        torch.cuda.synchronize()
    total = time.perf_counter() - t0

    t = np.array(times)
    return {
        "batch": x.shape[0],
        "p50_ms": round(float(np.percentile(t, 50)), 4),
        "p90_ms": round(float(np.percentile(t, 90)), 4),
        "p99_ms": round(float(np.percentile(t, 99)), 4),
        "mean_ms": round(float(t.mean()), 4),
        "throughput_img_s": round(iters * x.shape[0] / total, 1),
    }


def sweep(fn, make_input, batch_sizes, **kw):
    out = []
    for b in batch_sizes:
        r = benchmark(fn, make_input(b), **kw)
        print(f"    bs={b:<3d} p50={r['p50_ms']:.3f}ms p99={r['p99_ms']:.3f}ms  {r['throughput_img_s']:.0f} img/s")
        out.append(r)
    return out
