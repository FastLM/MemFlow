# MemFlow

**Memory is the Bottleneck — Rethinking KV Cache Retention for Scalable LLM Inference**

MemFlow is a generation-phase–aware KV-cache retention framework built for
**GPU-centric serving**: the whole sense–decide–act loop runs on the
accelerator, next to the fused attention kernel, with no per-step host
synchronization. Three coupled components:

1. **AEPD** — Attention Entropy Phase Detector (device-resident EMA + CUSUM
   on normalized attention entropy, `O(1)` update per decode step)
2. **PCRP** — Phase-Conditioned Retention Policy (GPU scoring/top-k kernels;
   phase-specific budgets, fp16→int8→int4 quantization aging)
3. **PPM** — Proactive Prefetch Manager (LSTM-lite default; also GRU-lite /
   MLP / HMM / Threshold-CUSUM / Fixed-W; async pinned DMA on copy streams,
   `B_pf ≤ 0.3·B_PCIe`)

The repo contains the **GPU control plane** (`memflow.gpu`, `csrc/cuda`),
the CPU reference implementation used for calibration and ablation
(`memflow.controller` et al.), HuggingFace / vLLM-style integration shims,
and unit tests.

## GPU execution model

```
        decode step t (fused attention kernel, e.g. FlashAttention-2)
                              │  attn maps (L,H,t)
                              ▼
              ┌──── entropy_kernel.cu ────┐   E_t = H̄_t/log t  (device scalar,
              │  per-head −Σ α log α       │   no host read-back)
              └─────────────┬─────────────┘
                            ▼
              ┌──── cusum_kernel.cu ────┐   Ê_t, S±_t, g_t, phase ∈ {I,II,III}
              │  AEPD state on device    │   state: 16-float header + 512-ring
              └─────────────┬───────────┘
              phase (device)│            ┌── pinned header mirror + event ──▶ host
                            ▼            │   (polled ≤1 step later: PPM input,
              ┌──── pcrp_kernel.cu ───┐  │    telemetry; never blocks decode)
              │  score_φ(j,t) top-k    │  │
              │  aging fp16→int8→int4  │  │
              └─────────────┬──────────┘  │
                            ▼             ▼
              HBM fp16 resident set   PPM: prob(transition in W=20)
              (tier arrays on GPU)    → top-K cold blocks under φ̂_{t+W}
                            ▲             → AsyncPrefetchManager H2D DMA
                            └─────────────┘  (QD=8 streams, PCIe cap 30%)
```

* **No host sync in the decode loop.** `E_t` is produced as a CUDA scalar by
  `attention_entropy_device`; the AEPD kernel updates EMA/CUSUM state in
  place; the PCRP scoring kernel reads the phase label *from device memory*;
  `k_max` and the aging rule tables are indexed on device. The host only
  launches kernels.
* **Pipelined control plane.** The 16-float AEPD header is mirrored to
  pinned memory each step with a non-blocking copy + event; the host polls
  the last completed snapshot (≤1 step stale, far inside the W=20-step
  prefetch horizon) to drive PPM and telemetry.
* **Real DMA paths.** Demoted blocks are quantized on device
  (`quantize_kernel.cu`) and moved D2H into pinned CPU-tier slots on a side
  stream; prefetches stage pinned→device copies through the C++
  `AsyncPrefetchManager` (queue depth 8, bandwidth-capped). NVMe spill is
  accounted byte-for-byte behind the same interface.

## Install

```bash
pip install -e ".[dev]"
```

Optional Transformers hook extras:

```bash
pip install -e ".[dev,transformers]"
```

### CUDA / C++ extension

Fused entropy aggregation, device CUSUM (AEPD), device scoring/aging
(PCRP), KV quantization-aging kernels, C++ controllers, phase-aware block
manager, and async prefetch DMA paths live under `csrc/` and build as
`memflow._C`:

```bash
# CUDA kernels + GPU control plane (requires CUDA toolkit + PyTorch CUDA build)
export MEMFLOW_BUILD_CUDA=1
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0"   # Ampere→Blackwell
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
| Entropy kernel | `csrc/cuda/entropy_kernel.cu` | `E_t = H̄_t / log t` (+ fused logits path, + device-scalar variant) |
| AEPD CUSUM | `csrc/cuda/cusum_kernel.cu` | Device EMA/CUSUM state, `O(1)` update, no host sync |
| PCRP kernels | `csrc/cuda/pcrp_kernel.cu` | Device `score_φ`, top-k aging, phase tables on GPU |
| Quantize kernel | `csrc/cuda/quantize_kernel.cu` | Aging: fp16→int8/int4/int2 |
| KV gather | `csrc/cuda/kv_gather_kernel.cu` | Materialize HBM-resident rows |
| AEPD (CPU ref) | `csrc/cpp/aepd.cpp` | O(1) CUSUM: `Ê_t`, `S±_t`, `g_t` |
| Block manager | `csrc/cpp/block_manager.cpp` | `score_φ`, `k_max = ⌊M_φ/b_KV⌋` eviction |
| Prefetch I/O | `csrc/cpp/prefetch.cpp` | Async H2D, QD=8, `B_pf ≤ 0.3 B_PCIe` |
| Bindings | `csrc/cpp/bindings.cpp` | `memflow._C` pybind11 module |

Without CUDA, the pure-Python stack still runs; `memflow.cuda_ext` falls
back to the NumPy/PyTorch reference path and `GpuMemFlowController` raises
an informative error (use `MemFlowController`).

## Quick start (GPU)

```python
from memflow import GpuMemFlowController, MemFlowConfig

cfg = MemFlowConfig(m_max_tokens=None)      # None → M_max = 0.45×Full-KV, free-HBM clip
ctrl = GpuMemFlowController(cfg, num_layers=32, num_kv_heads=8, head_dim=128)  # LLaMA-3-8B-like

ctrl.on_prefill(prompt_len=4096, gen_len_hint=500)
for step in range(prompt_len + 1, prompt_len + gen_len + 1):
    # attn_probs: (L, H, step) CUDA tensor from the attention kernel
    trace = ctrl.on_decode_step(step, attn_probs, new_key=k_t, new_value=v_t)

keep = ctrl.retained_positions()   # HBM-resident token indices (sync; call outside loop)
print(ctrl.summary())              # exact tier census
```

Synthetic three-phase episode (high → plateau → decay entropy), no model
needed:

```python
traces = ctrl.run_synthetic_episode(prompt_len=4096, gen_len=500, seed=0)
print(ctrl.summary())
```

## Quick start (CPU reference)

```python
from memflow import MemFlowController, MemFlowConfig

cfg = MemFlowConfig(m_max_tokens=4096)  # HBM token budget M_max
ctrl = MemFlowController(cfg, num_layers=32, num_kv_heads=8, head_dim=128)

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
| AEPD | max transitions / episode | 2 (I→II, II→III) |
| PCRP | μ_I / μ_II / μ_III | 0.85 / 0.50 / 0.15 |
| PCRP | γ / σ (sink) | 0.99 / 5.0 |
| PCRP budgets | M_I / M_II / M_III | 1.0 / 0.55 / 0.25 × M_max |
| PCRP | M_max | 0.45 × Full-KV bytes (free-HBM clip) |
| PPM | LSTM/GRU h / W_h / W | 32 / 50 / 20 |
| PPM | MLP width / κ_pf | 64 / 0.6 κ |
| PPM | PCIe cap | 30% peak |

Key formulae:

- `E_t = H̄_t / log(t)`, `Ê_t = β Ê_{t-1} + (1-β) E_t`
- `g_t = max(0, g_{t-1} + |Ê_t − Ê_{t-1}| − δ₀)`, fire if `max(S⁺, S⁻, g_t) > κ`
- `score_φ(j,t) = μ_φ · ā_j + (1-μ_φ) · r_j + σ · 1[sink(j)]`
- `F_t = top-K_{j∉HBM} score_{φ̂_{t+W}}(j, t+W)`
- Predictors share `f_t = (Ê_t, ΔÊ_t, g_t, σ²_t)` over window `W_h`

Quantization-aging schedule (tier transitions per phase):

| Phase | HBM budget | HBM→CPU | CPU→NVMe | NVMe→evict |
|-------|-----------|---------|----------|------------|
| I | `M_max` | fp16→int8 | int8→int4 | 3W steps |
| II | `0.55 M_max` | fp16→int8 | int8→int4 | 2W steps |
| III | `0.25 M_max` | fp16→int4 | int4→int2 | W steps |

Override via `MemFlowConfig(...)`.

## Evaluation highlights

Accuracy under each method's default memory policy (LLaMA-3-8B;
token-eviction baselines at `k=0.3S`; LongBench aggregate F1/ROUGE,
RULER accuracy %):

| Method | LB-8K | LB-32K | LB-64K | RULER-32K | RULER-64K | RULER-128K |
|--------|-------|--------|--------|-----------|-----------|------------|
| Full-KV | 47.3 | 45.1 | 43.8 | 91.2 | 88.7 | 84.4 |
| StreamingLLM | 41.2 | 36.9 | 33.1 | 78.6 | 71.3 | 64.7 |
| H2O | 44.8 | 42.2 | 40.7 | 85.2 | 79.5 | 72.1 |
| SnapKV | 45.9 | 43.2 | 40.2 | 87.1 | 82.3 | 79.4 |
| Quest | 46.0 | 43.5 | 41.5 | 88.6 | 83.5 | 77.0 |
| KIVI (int2) | 46.1 | 44.0 | 42.9 | 88.4 | 85.6 | 74.8 |
| **MemFlow** | **46.9** | **44.6** | **43.1** | **90.3** | **87.9** | **83.2** |

Iso-peak-HBM (MemFlow's M_max capped byte-for-byte to H2O's 5.9 GB peak):

| Method | Peak HBM (GB) | LB-64K | RULER-64K | RULER-128K |
|--------|---------------|--------|-----------|------------|
| H2O (`k=0.3S`) | 5.9 | 40.7 | 79.5 | 72.1 |
| MemFlow (default) | 7.2 | 43.1 | 87.5 | 83.2 |
| MemFlow (iso-peak) | 5.9 | 42.2 | 85.8 | 81.4 |

Hardware generality (decode throughput vs. H2O; peak-KV reduction vs.
Full-KV; LLaMA-3-8B):

| GPU (HBM) | Bandwidth | Thru. vs. H2O | KV↓ |
|-----------|-----------|---------------|-----|
| A100 (80 GB) | 2 TB/s | 1.40× | 58–71% |
| H100 (80 GB) | 3.35 TB/s | 1.85× | 66% |
| B200 (192 GB) | 8 TB/s | 1.57× | 64% |

On RTX 4090 (24 GB) Full-KV cannot launch at 64K/B=8 at all; the same
phase structure and method ordering hold. Cross-model (64K, B=8,
hyperparameters from LLaMA-3-8B only): Mistral-7B 1.9×/64% KV↓,
Qwen-2-7B 1.7×/59%, LLaMA-3-70B 2.1×/68% (accuracy gaps ≤ 1.5 pp).

Ablation attribution (A100, same replay):

| Variant | Effect |
|---------|--------|
| –AEPD (static μ=0.5, static 0.4·M_max) | throughput 1.35× worse |
| –PCRP aging (binary evict/retain) | footprint 1.28× worse |
| –PPM (reactive reload) | P95 latency 2.07× worse |
| Fixed-W instead of LSTM-lite | P95 1.5× worse (F1 0.61 vs 0.83) |
| Oracle-phase instead of LSTM-lite | P95 only ≈8% better |

Prefetch predictor family (identical AEPD+PCRP, 200 held-out episodes,
W=20): LSTM-lite F1 0.83 (default, 48 µs/step host), GRU-lite 0.81 (39 µs),
MLP-W_h 0.74, HMM 0.71, Threshold-CUSUM 0.68 (calibration-free cold
start), Fixed-W 0.61; no-PPM P95 is 2.07×.

Generation-length sweep (LLaMA-3-8B, 64K, B=8): advantage over H2O grows
from 1.16× at G=32 to 1.57× at G=512 (1.52× at G=1024); time-averaged HBM
reduction improves 52%→71% while accuracy stays within 0.9 pp of Full-KV.

Cluster scale (8×A100 node, LongBench-style Poisson load, S=64K, G=128):
MemFlow cuts GPU energy 47% vs. Full-KV and 28% vs. H2O (1,915 vs. 3,610 /
2,660 mJ/token), sustains 1,174 tok/s (vs. 705 Full-KV), costs
$2.90/1M tokens (vs. $4.73 / $3.74), and lowers node power 3.9→2.7 kW
(−31%). Reactive spill (–PPM) raises NVMe traffic 0.90→2.19 GB/s and total
energy +19.7%.

Controller overhead per decode step (LLaMA-3-8B): AEPD < 0.02 ms,
PCRP < 0.08 ms, PPM < 0.05 ms — total < 0.15 ms, masked by the ≥ 5 ms GPU
decode. Detection quality: AEPD boundary MAE 3.1 steps; PPM
precision/recall 72%/81% (I→II) and 84%/88% (II→III).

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
  gpu.py         # GPU control plane: GpuMemFlowController (device AEPD→PCRP→PPM)
  controller.py  # CPU reference controller
  phase.py       # AEPD (Python reference)
  retention.py   # PCRP (Python reference)
  prefetch.py    # PPM manager
  predictors.py  # PPM predictor family
  eval/          # LongBench / RULER / SCROLLS + baselines
  energy/        # cluster mJ/token and $/1M accounting
  profiling/     # roofline ρ, BW-Sweep, Nsight helpers
  serving/       # DuoAttention compose + beam shared phase
  ...
csrc/            # CUDA kernels (entropy/cusum/pcrp/quantize/gather) + C++
scripts/         # run_benchmarks / run_energy / run_bw_sweep / run_nsight
tests/
```

## Tests

```bash
pytest -q          # GPU tests auto-skip without CUDA extension/device
```

## Notes

- Entropy is normally reduced inside a fused attention kernel (`O(LH)`); the
  reference paths also accept full attention maps or pre-reduced per-head
  entropies.
- The GPU control plane keeps AEPD/PCRP state on device; PPM decisions are
  pipelined one step through pinned memory (well inside the W=20 horizon) so
  the decode loop never blocks on the host.
- CPU-tier bytes move over real pinned DMA on side streams; NVMe spill is
  accounted byte-for-byte behind an interface compatible with a vLLM block
  mover — swap in production movers without touching the control plane.
- Dataset runners accept official JSON/JSONL roots; `--synthetic` exercises
  the full metrics path without downloads.
