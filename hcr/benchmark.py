import time

import numpy as np
import torch


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_forward(model, inputs, repeats, warmup=10):
    for _ in range(warmup):
        model(inputs)
    synchronize(inputs.device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(inputs)
        synchronize(inputs.device)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def measure_latency(model, device, batch_size=256, size=28):
    model = model.to(device).eval()
    single = time_forward(model, torch.randn(1, 1, size, size, device=device), repeats=300)
    batch = time_forward(model, torch.randn(batch_size, 1, size, size, device=device), repeats=30)
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "threads": torch.get_num_threads(),
        "single_ms": round(single * 1000, 3),
        "batch_size": batch_size,
        "batch_ms": round(batch * 1000, 2),
        "images_per_second": round(batch_size / batch),
    }
