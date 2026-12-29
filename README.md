# SpamShield

Local message classification experiments for Linux x86-64. The runtime has separate CPU and CUDA environments. The synthetic training check exercises a gradient update without reading a corpus.

## Quick start

From the repository root, use GNU Make and Python 3 with venv support. Setup installs uv locally and resolves the locked environment using CPython 3.11. The checks run offline after setup.

```fish
make setup
make doctor-cpu
make check
.venv/bin/spamshield --help
make clean-generated
```

For GPU work, run `make setup-cuda` and `make doctor`. The latter requires a compatible NVIDIA driver, CUDA-enabled PyTorch and a visible GPU. It verifies the placement and finiteness of inputs, weights, logits and gradients. Select the CUDA index and CPU thread budget in configs/runtime.toml.

The synthetic check writes .generated/smoke.json. Cleanup preserves unrelated files and refuses symlinks.
