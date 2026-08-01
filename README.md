# MemFlow

**Memory is the Bottleneck — Rethinking KV Cache Retention for Scalable LLM Inference**

MemFlow is a generation-phase–aware KV retention framework with three coupled components:

1. **AEPD** — Attention Entropy Phase Detector (CUSUM on normalized attention entropy)
2. **PCRP** — Phase-Conditioned Retention Policy (phase-specific scores, budgets, fp16→int8→int4 aging)
3. **PPM** — Proactive Prefetch Manager (LSTM-lite forecasts transitions and pre-warms cold blocks)

This repository is a complete Python reference implementation of the algorithms in the paper (Equations 1–6, Algorithm 1, Tables 1 & 8, Appendix C), including a synthetic decode demo, offline LSTM calibration, HuggingFace / vLLM-style integration shims, and unit tests.

## Install

```bash
pip install -e ".[dev]"
```

Optional Transformers hook extras:

```bash
pip install -e ".[dev,transformers]"
```

### CUDA / C++ extension

The paper's fused entropy aggregation, KV quantization-aging kernels, C++ AEPD
controller, phase-aware block manager, and async prefetch DMA paths live under
`csrc/` and build as `memflow._C`:

```bash
# CUDA kernels + async prefetch (requires CUDA toolkit + PyTorch CUDA build)
export MEMFLOW_BUILD_CUDA=1
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
pip install -e . --no-build-isolation
# or:
bash scripts/build_cuda.sh

# CPU-only C++ controllers (AEPD / PCRP / entropy reference; no nvcc needed)
MEMFLOW_BUILD_CPU=1 python setup.py build_ext --inplace
```

JIT (dev) without reinstalling:

```python
import memflow.jit
memflow.jit.load()
from memflow.cuda_ext import attention_entropy
```

| Component | Path | Role |
|-----------|------|------|
| Entropy kernel | `csrc/cuda/entropy_kernel.cu` | Def. 1: `E_t = H̄_t / log t` (+ fused logits path) |
| Quantize kernel | `csrc/cuda/quantize_kernel.cu` | Table 1 aging: fp16→int8/int4/int2 |
| KV gather | `csrc/cuda/kv_gather_kernel.cu` | Materialize HBM-resident rows |
| AEPD | `csrc/cpp/aepd.cpp` | O(1) CUSUM controller (Eq. 4–5 / App. C) |
| Block manager | `csrc/cpp/block_manager.cpp` | vLLM-style PCRP / Algorithm 1 |
| Prefetch I/O | `csrc/cpp/prefetch.cpp` | Async H2D, QD=8, 30% PCIe cap |
| Bindings | `csrc/cpp/bindings.cpp` | `memflow._C` pybind11 module |

Without CUDA, the pure-Python stack still runs; `memflow.cuda_ext` falls back
to the NumPy/PyTorch reference path.

## Quick start

```python
from memflow import MemFlowController, MemFlowConfig

cfg = MemFlowConfig(m_max_tokens=4096)  # HBM token budget M_max
ctrl = MemFlowController(
    cfg,
    num_layers=32,   # LLaMA-3-8B-like
    num_kv_heads=8,
    head_dim=128,
)

# Synthetic three-phase episode (Figure 2-style entropy trajectory)
traces = ctrl.run_synthetic_episode(prompt_len=4096, gen_len=500, seed=0)
print(ctrl.stats())
print("transitions:", ctrl.cache.aepd.events)
```

CLI demo:

```bash
python -m memflow.examples.demo_decode --prompt-len 4096 --gen-len 500
```

Calibrate PPM LSTM-lite (200 episodes, Appendix C):

```bash
python -m memflow.examples.calibrate_lstm --episodes 50 --out ppm_lstm.pt
```

## Decode-loop integration

```python
from memflow import MemFlowController

ctrl = MemFlowController(num_layers=32, num_kv_heads=8, head_dim=128)
ctrl.on_prefill(prompt_len)

for step in range(prompt_len + 1, prompt_len + gen_len + 1):
    # attn_probs: (L, H, step) from attention kernel / output_attentions
    trace = ctrl.on_decode_step(step, attn_probs, new_key=k_t, new_value=v_t)
    keep = ctrl.retained_positions()   # HBM-resident token indices
```

HuggingFace:

```python
from memflow.integration import MemFlowAttentionHook
from memflow import MemFlowController

hook = MemFlowAttentionHook(MemFlowController(num_layers=32, num_kv_heads=8, head_dim=128))
hook.begin_generate(prompt_len)
# after each forward with output_attentions=True:
hook.on_forward(outputs.attentions, step=current_len)
```

## Hyperparameters (Table 8)

| Module | Param | Value |
|--------|-------|-------|
| AEPD | κ / δ₀ / β | 0.15 / 0.02 / 0.9 |
| PCRP | μ_I / μ_II / μ_III | 0.85 / 0.50 / 0.15 |
| PCRP | γ / σ (sink) | 0.99 / 5.0 |
| PCRP budgets | M_I / M_II / M_III | 1.0 / 0.55 / 0.25 × M_max |
| PPM | LSTM h / W_h / W | 32 / 50 / 20 |

Override via `MemFlowConfig(...)`.

## Package layout

```
memflow/                 # Python control plane
  config.py              # Table 8 + Table 1 schedules
  phase.py / retention.py / prefetch.py
  cache.py / controller.py
  cuda_ext.py            # Facade over memflow._C
  jit.py                 # torch.utils.cpp_extension JIT loader
  integration/ examples/
csrc/                    # CUDA + C++ (Appendix C)
  include/memflow/       # Headers
  cuda/                  # entropy / quantize / gather kernels
  cpp/                   # AEPD, block manager, prefetch, pybind
tests/
scripts/build_cuda.sh
```

## Tests

```bash
pytest -q
```

## Notes

- Entropy is normally reduced inside a fused attention kernel (`O(LH)`); this reference accepts full attention maps or pre-reduced per-head entropies.
- Tier I/O is simulated in-process (pinned DMA / NVMe paths are interface-compatible with a C++ vLLM extension as described in Appendix C).
- Production serving should keep the same control plane (`AEPD → PCRP → PPM`) while swapping `TierStore` for real GPU/CPU/NVMe block movers.

## Citation

```
MemFlow: Memory is the Bottleneck—Rethinking KV Cache Retention for Scalable LLM Inference.
ATC '26.
```
