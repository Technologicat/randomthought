#!/usr/bin/python
"""Time CVAE training steps under each precision option, to choose `amp_dtype` in `main.py` for a GPU.

The model is variant 11 at latent dimension 20, trained on random images in batches of 512. For each option, it
times `n_steps` training steps after a warm-up, and prints the time a step, the training time 200 epochs of MNIST
would take at that rate (118 steps an epoch), the peak GPU memory, and whether the losses stayed finite.

The options are float32 with TF32 disabled, float32 with TF32 enabled, bfloat16 autocast, and float16 autocast with
a gradient scaler. Needs a GPU, NVIDIA or AMD (ROCm).

From the top-level `randomthought` directory::

    python -m demo.precision          # 100 steps an option
    python -m demo.precision 20       # fewer, for a slow GPU
"""

import sys
import time

import torch

from randomthought import CVAE

def run(label, *, tf32, amp_dtype, n_steps, n_warmup=10):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.manual_seed(0)
    model = CVAE(latent_dim=20, variant=11).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, eps=1e-7)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    batches = torch.split(torch.rand(512 * 8, 1, 28, 28, device="cuda"), 512)
    for i in range(n_warmup):
        model.train_step(batches[i % 8], optimizer, amp_dtype=amp_dtype, scaler=scaler)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = [model.train_step(batches[i % 8], optimizer, amp_dtype=amp_dtype, scaler=scaler) for i in range(n_steps)]
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n_steps
    finite = all(torch.isfinite(loss).item() for loss in losses)
    memory = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    print(f"{label:16s} {1000 * dt:8.1f} ms/step  -> {118 * 200 * dt / 3600:5.2f} h of training steps for 200 epochs;"
          f"  peak {memory:4.1f} GiB;  losses finite: {finite}", flush=True)

def main(n_steps):
    print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
    run("float32 strict", tf32=False, amp_dtype=None, n_steps=n_steps)
    run("float32, TF32", tf32=True, amp_dtype=None, n_steps=n_steps)
    run("bfloat16", tf32=True, amp_dtype=torch.bfloat16, n_steps=n_steps)
    run("float16, scaler", tf32=True, amp_dtype=torch.float16, n_steps=n_steps)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
