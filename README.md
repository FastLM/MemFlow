# MemFlow

**Memory is the Bottleneck — Rethinking KV Cache Retention for Scalable LLM Inference**

MemFlow is a generation-phase–aware KV retention framework with three coupled components:

1. **AEPD** — Attention Entropy Phase Detector (CUSUM on normalized attention entropy)
2. **PCRP** — Phase-Conditioned Retention Policy (phase-specific scores, budgets, fp16→int8→int4 aging)
3. **PPM** — Proactive Prefetch Manager (default LSTM-lite; also GRU-lite / MLP / HMM / Threshold-CUSUM / Fixed-W)

Python reference implementation with a synthetic decode demo, offline LSTM calibration, HuggingFace / vLLM-style integration shims, CUDA/C++ kernels, and unit tests.

## Install

```bash
pip install -e ".[dev]"
```

Optional Transformers hook extras:

```bash
pip install -e ".[dev,transformers]"
```

### CUDA / C++ extension

Fused entropy aggregation, KV quantization-aging kernels, C++ AEPD controller,
phase-aware block manager, and async prefetch DMA paths live under `csrc/` and
build as `memflow._C`:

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
| Entropy kernel | `csrc/cuda/entropy_kernel.cu` | `E_t = H̄_t / log t` (+ fused logits path) |
| Quantize kernel | `csrc/cuda/quantize_kernel.cu` | Aging: fp16→int8/int4/int2 |
| KV gather | `csrc/cuda/kv_gather_kernel.cu` | Materialize HBM-resident rows |
| AEPD | `csrc/cpp/aepd.cpp` | O(1) CUSUM: `Ê_t`, `S±_t`, `g_t` |
| Block manager | `csrc/cpp/block_manager.cpp` | `score_φ`, `k_max = ⌊M_φ/b_KV⌋` eviction |
| Prefetch I/O | `csrc/cpp/prefetch.cpp` | Async H2D, QD=8, `B_pf ≤ 0.3 B_PCIe` |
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

# Synthetic three-phase episode (high → plateau → decay entropy)
traces = ctrl.run_synthetic_episode(prompt_len=4096, gen_len=500, seed=0)
print(ctrl.stats())
print("transitions:", ctrl.cache.aepd.events)
```

CLI demo:

```bash
python -m memflow.examples.demo_decode --prompt-len 4096 --gen-len 500
```

Calibrate a PPM predictor:

```bash
python -m memflow.examples.calibrate_ppm --predictor lstm_lite --episodes 50 --out ppm_lstm.pt
python -m memflow.examples.calibrate_ppm --predictor gru_lite --out ppm_gru.pt
python -m memflow.examples.calibrate_ppm --predictor hmm
```

Select at runtime via `MemFlowConfig(ppm_predictor=PrefetchPredictor.GRU_LITE)`.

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

## Hyperparameters

| Module | Param | Value |
|--------|-------|-------|
| AEPD | κ / δ₀ / β | 0.15 / 0.02 / 0.9 |
| PCRP | μ_I / μ_II / μ_III | 0.85 / 0.50 / 0.15 |
| PCRP | γ / σ (sink) | 0.99 / 5.0 |
| PCRP budgets | M_I / M_II / M_III | 1.0 / 0.55 / 0.25 × M_max |
| PPM | LSTM/GRU h / W_h / W | 32 / 50 / 20 |
| PPM | MLP width / κ_pf | 64 / 0.6 κ |

Key formulae:

- `E_t = H̄_t / log(t)`, `Ê_t = β Ê_{t-1} + (1-β) E_t`
- `score_φ(j,t) = μ_φ · ā_j + (1-μ_φ) · r_j + σ · 1[sink(j)]`
- `F_t = top-K_{j∉HBM} score_{φ̂_{t+W}}(j, t+W)`
- Predictors share `f_t = (Ê_t, ΔÊ_t, g_t, σ²_t)` over window `W_h`

Override via `MemFlowConfig(...)`.

## Benchmarks, energy, profiling

```bash
# LongBench / RULER / SCROLLS (synthetic fixtures; or pass dataset roots)
python scripts/run_benchmarks.py --synthetic --method memflow --out results/bench.json
python scripts/run_benchmarks.py --method h2o --longbench-root /data/longbench

# Cluster energy / cost (GPU + DRAM + PCIe + NVMe, $/1M tok)
python scripts/run_energy.py --out results/energy.json

# BW-Sweep (attention+KV bandwidth isolation) + Nsight command helpers
python scripts/run_bw_sweep.py --device cpu --out results/bw_sweep.json
python scripts/run_bw_sweep.py --print-ncu
bash scripts/run_nsight.sh
```

## Serving: DuoAttention + beam

```python
from memflow.serving import (
    DuoHeadClassifier, compose_duo_scores, duo_budgets, select_duo_resident,
    BeamMemFlowController,
)

# DuoAttention: retrieval vs streaming heads with phase-specific budgets
clf = DuoHeadClassifier(num_kv_heads=8, retrieval_frac=0.25)
budgets = duo_budgets(cfg, duo_cfg, phase, seq_len)
keep = select_duo_resident(compose_duo_scores(pcrp, phase, t, head_attn=attn, classifier=clf), budgets, seq_len=seq_len)

# Beam search: shared AEPD phase from best beam; PCRP per beam
beam = BeamMemFlowController(cfg, beam_width=4)
beam.prefill(prompt_ids)
result = beam.step_with_attentions(per_beam_attns, logits, step=t)
# effective HBM ≈ shared_prefix + suffixes (≪ beam_width × full KV)
```

## Package layout

```
memflow/
  eval/          # LongBench / RULER / SCROLLS + baselines
  energy/        # cluster mJ/token and $/1M accounting
  profiling/     # roofline ρ, BW-Sweep, Nsight helpers
  serving/       # DuoAttention compose + beam shared phase
  predictors.py  # PPM predictor family
  ...
csrc/            # CUDA + C++
scripts/         # run_benchmarks / run_energy / run_bw_sweep / run_nsight
tests/
```

## Tests

```bash
pytest -q
```

## Notes

- Entropy is normally reduced inside a fused attention kernel (`O(LH)`); this reference accepts full attention maps or pre-reduced per-head entropies.
- Tier I/O is simulated in-process (pinned DMA / NVMe paths are interface-compatible with a C++ vLLM extension).
- Production serving should keep the same control plane (`AEPD → PCRP → PPM`) while swapping `TierStore` for real GPU/CPU/NVMe block movers.
- Dataset runners accept official JSON/JSONL roots; `--synthetic` exercises the full metrics path without downloads.
