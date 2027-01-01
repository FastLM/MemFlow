# MemFlow

**Memory is the Bottleneck — Rethinking KV Cache Retention for Scalable LLM Inference**

MemFlow is a generation-phase–aware KV retention framework with three coupled components:

1. **AEPD** — Attention Entropy Phase Detector (CUSUM on normalized attention entropy, with per-episode thresholds)
2. **PCRP** — Phase-Conditioned Retention Policy (ranks by the latest attention mass, sets HBM residency from that row's support, and ages cold KV through fp16→int8→int4)
3. **PPM** — Proactive Prefetch Manager (default LSTM-lite; also GRU-lite / MLP / HMM / Threshold-CUSUM / Fixed-W)

The repo ships a tensorized GPU controller (`memflow.gpu`) backed by
CUDA/C++ kernels, a pure-Python reference controller, trace-replay
experiments, and HuggingFace / vLLM-style integration shims.

## GPU execution model

```
attn (L,H,t) ─▶ entropy_kernel ─▶ E_t (device scalar) ─▶ cusum_kernel ─▶ phase
                                                                           │
per-token state on device ◀── pcrp_observe ◀── mean attention              │
        │                                                                  ▼
        └──────────────────────────────▶ pcrp_score ─▶ argsort ─▶ pcrp_age
                                                                     │
        HBM pool (M_max fp16 slots) ◀──────▶ packed int8/int4/int2 cold arenas
                 ▲                                                   │
                 └──────── staging buffer ◀── PPM prefetch ◀─────────┘
```

* **Device-resident state.** Entropy reduction, CUSUM, scoring and aging run
  on device tensors. The host reads back the 16-float AEPD header and the
  tier vector each step to drive PPM, telemetry and data movement.
* **Bounded HBM.** Resident KV lives in a pool of at most `M_max` slots.
  `M_max` defaults to 0.45 × Full-KV, clipped by free HBM and by an optional
  `iso_peak_bytes` cap. The active budget follows the attention support of
  the latest row and stays at or below `M_max`.
* **Packed cold tiers.** Demoted rows are quantized per head and bit-packed
  in pinned host memory. The NVMe tier is a separate host arena; no disk I/O
  is performed.
* **Prefetch.** Candidate rows are copied on a side CUDA stream, capped at
  30% of PCIe bandwidth per step. Prefetch never changes which tokens PCRP
  keeps, so the HBM budget always holds.
* **Fallback.** Without the CUDA extension the same controller runs as
  vectorized PyTorch on CUDA or CPU.

## Install

```bash
pip install -e ".[dev]"
```

Optional Transformers hook extras:

```bash
pip install -e ".[dev,transformers]"
```

### CUDA / C++ extension

Entropy, CUSUM, scoring/aging, quantization and gather kernels, C++
controllers and async prefetch I/O live under `csrc/`:

```bash
# CUDA kernels + GPU control plane (requires CUDA toolkit + PyTorch CUDA build)
export MEMFLOW_BUILD_CUDA=1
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
| AEPD CUSUM | `csrc/cuda/cusum_kernel.cu` | Device EMA/CUSUM state update |
| PCRP kernels | `csrc/cuda/pcrp_kernel.cu` | Device ranking scores and quantization aging |
| Quantize kernel | `csrc/cuda/quantize_kernel.cu` | Aging: fp16→int8/int4/int2 |
| KV gather | `csrc/cuda/kv_gather_kernel.cu` | Materialize HBM-resident rows |
| AEPD (CPU ref) | `csrc/cpp/aepd.cpp` | O(1) CUSUM: `Ê_t`, `S±_t`, `g_t` |
| Block manager | `csrc/cpp/block_manager.cpp` | Rank by score, keep the live HBM budget |
| Prefetch I/O | `csrc/cpp/prefetch.cpp` | Async H2D, QD=8, `B_pf ≤ 0.3 B_PCIe` |
| Bindings | `csrc/cpp/bindings.cpp` | `memflow._C` pybind11 module |

## Quick start (GPU)

This minimal accounting-only example runs without model weights or the optional
CUDA extension. It uses the PyTorch CUDA fallback when the extension is absent.

```python
import torch
from memflow import GpuMemFlowController, MemFlowConfig

ctrl = GpuMemFlowController(
    MemFlowConfig(m_max_tokens=16),
    num_layers=2, num_kv_heads=2, head_dim=8, device="cuda",
)
ctrl.on_prefill(32)
attn_probs = torch.full((2, 2, 33), 1 / 33, device="cuda")
trace = ctrl.on_decode_step(33, attn_probs)
print(trace.hbm_tokens, trace.budget)
print(ctrl.summary())
```

To retain actual KV tensors, pass `keys` and `values` to `on_prefill`, then
`new_key` and `new_value` to each `on_decode_step` call. Their shapes are
`[prompt_len, L, H_kv, D]` and `[L, H_kv, D]`, respectively.

Pass `entropy=` to supply a kernel-side reduction, or `phase=` to override
AEPD. `MemFlowConfig().ablation("no_aepd" | "no_aging" | "no_ppm" |
"fixed_w" | "no_phase3" | "oracle")` returns ablation variants.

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
| AEPD | κ / δ₀ ceilings, β | 0.15 / 0.02 / 0.9 |
| AEPD | adaptive thresholds | warmup 32; κ ≥ 0.025, δ₀ ≥ 0.004 |
| AEPD | max transitions / episode | 2 (I→II, II→III) |
| AEPD | refractory / settle after a fire | 24 / 40 steps |
| AEPD | trailing baseline window | 64 |
| PCRP | ranking | latest attention mass (`pcrp_rank_mass`) |
| PCRP | history EMA λ | 0, so the history feature is the latest row |
| PCRP | coverage target / support EMA | 0.98 / 0.80 |
| PCRP | residency margin | starts at 1, cap 1.8; rises when the previous keep-set misses the target |
| PCRP | σ (sink bonus) | 0 |
| PCRP | CPU dwell before NVMe | W steps |
| PCRP | M_max | 0.45 × Full-KV bytes (free-HBM clip); a cap, not the live budget |
| PPM | LSTM/GRU h / W_h / W | 32 / 50 / 20 |
| PPM | MLP width / κ_pf | 64 / 0.6 κ |
| PPM | PCIe cap | 30% peak |

Key formulae:

- `E_t = H̄_t / log(t)`, `Ê_t = β Ê_{t-1} + (1-β) E_t`
- Each episode sets its own `κ` and `δ₀` from warmup jitter, clipped by the ceilings above
- `g_t = max(0, g_{t-1} + max(0, −ΔÊ_t) − δ₀)`, fire if `max(S⁻, g_t) > κ` (`aepd_fire_on_rise=True` restores two-sided firing). The baseline restarts after each fire, and a fire clears the support estimate
- Default score is the latest attention mass: `score(j,t) = α_{t,j}`. `τ_j` still updates when a token gets above-uniform attention
- `k*` is the smallest token count whose latest-row mass reaches the coverage target. Live HBM size is `min(M_max, ceil(margin · EMA(k*)))`
- If the previous keep-set covers less than the target, `margin ← min(1.8, margin · target / coverage)`; otherwise the margin decays toward 1
- `F_t = top-K_{j∉HBM} score(j, t+W)`
- Predictors share `f_t = (Ê_t, ΔÊ_t, g_t, σ²_t)` over window `W_h`

The older recency mix remains available with `pcrp_rank_mass=False`:
`score_φ(j,t) = μ_φ · h_j + (1-μ_φ) · r̃_j + σ · 1[sink(j)]`, where `r̃_j`
is recency scaled onto the same total mass as the history feature. The
fixed phase budgets `1.0 / 0.55 / 0.25 × M_max` apply only when
`pcrp_adaptive_budget=False`.

Quantization-aging schedule (tier transitions per phase):

| Phase | HBM budget | HBM→CPU | CPU→NVMe | NVMe→evict |
|-------|-----------|---------|----------|------------|
| I | support, capped by `M_max` | fp16→int8 | int8→int4 | 3W steps |
| II | support, capped by `M_max` | fp16→int8 | int8→int4 | 3W steps |
| III | support, capped by `M_max` | fp16→int4 | int4→int2 | 3W steps |

A phase change still updates cold precision. It does not cut the HBM
budget by a fixed fraction. The NVMe window stays at 3W so a token dropped
from HBM can return if attention comes back to it. Cold tokens can be
re-promoted. Override via `MemFlowConfig(...)`.

## Experiments and figures

```bash
pip install -e ".[figures,transformers]"

# Synthetic workload (functional check only)
python scripts/make_figures.py --out results/figures/mps/synthetic

# Record attention from a real model, then replay it
python scripts/record_traces.py --model Qwen/Qwen2.5-0.5B \
    --data data/*.jsonl --out results/traces
python scripts/make_figures.py --traces results/traces --out results/figures/mps/real
```

The script produces ten figures plus `summary.json`: attention bandwidth,
entropy phases, CUSUM internals, tier residency, policy comparison (matched
mean and iso-peak budgets), generation-length sweep, ablations, predictor
comparison, controller overhead, and an analytic throughput/energy model for
A100/H100/B200.

Replay is open-loop and reports *attention coverage* (share of attention on
HBM-resident tokens), which is a proxy rather than task accuracy. Reload
stalls and the energy figure are modeled; bandwidth and overhead are
measured on the host running the script.

### Numbered experiment suite

```bash
python -m experiments.run --list
python -m experiments.run --run r1 --model Qwen/Qwen2.5-0.5B \
    --data /path/to/longbench/data --extra-models gpt2
python -m experiments.run --run r1 --tasks 3 10-13   # subset; finished tasks are skipped
python -m experiments.run --run r1 --status
```

Each task writes `run.log`, `result.json`, CSV tables and figures under
`results/experiments/<run>/task_XX_<name>/`; `INDEX.md` summarizes the run.
Every task is tagged `measured`, `replay` or `modeled`. `--scale small`
(default) is sized for a workstation; `--scale full` needs a GPU.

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
  gpu.py         # GpuMemFlowController (tensorized AEPD→PCRP→PPM)
  controller.py  # CPU reference controller
  phase.py       # AEPD (Python reference)
  retention.py   # PCRP (Python reference)
  prefetch.py    # PPM manager
  predictors.py  # PPM predictor family
  eval/          # trace replay, LongBench / RULER / SCROLLS + baselines
  energy/        # cluster mJ/token and $/1M accounting
  profiling/     # roofline ρ, BW-Sweep, Nsight helpers
  serving/       # DuoAttention compose + beam shared phase
  ...
csrc/            # CUDA kernels (entropy/cusum/pcrp/quantize/gather) + C++
scripts/         # make_figures / record_traces / benchmarks / profiling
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
- The reference controller runs in accounting-only mode unless K/V are
  passed to `on_prefill`.
- `run_energy.py` and the `--synthetic` benchmark path use preset values;
  use `make_figures.py` for results computed by the controller.
