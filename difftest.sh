#!/bin/bash
# The async allocator helps with VRAM fragmentation, so it is good when pushing the limits.
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync python -m demo.difftest
