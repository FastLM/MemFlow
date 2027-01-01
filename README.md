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

Phase is \(\phi \in \{\mathrm{I},\mathrm{II},\mathrm{III}\}\). The prefetch horizon is \(W = 20\). Defaults below are the values in `MemFlowConfig`; override them with `MemFlowConfig(...)`.

### AEPD

Macro entropy and its EMA, with \(\beta = 0.9\):

\[
E_t = \frac{\bar H_t}{\log t},\qquad
\hat E_t = \beta\,\hat E_{t-1} + (1-\beta)\,E_t.
\]

After a warmup of \(T_w = 32\) EMA samples, the episode sets its own thresholds from that warmup:

\[
\delta_0 = \mathrm{clip}\!\left(\tfrac12\,\mathrm{sd}(\Delta\hat E),\; 0.004,\; 0.02\right),
\qquad
\kappa = \mathrm{clip}\!\left(4\,\max\!\big(\mathrm{sd}(\hat E),\,\mathrm{sd}(\Delta\hat E)\big),\; 0.025,\; 0.15\right).
\]

The residual uses a trailing baseline of length 64. Detection is a one-sided drop score, accumulated with the same \(\beta\):

\[
z_t = \hat E_t - \hat\mu_t,\qquad
S^-_t = \max\{0,\; \beta S^-_{t-1} - (z_t + \delta_0)\},
\]
\[
g_t = \max\{0,\; g_{t-1} + \max(0,\,-\Delta\hat E_t) - \delta_0\}.
\]

A phase advances when \(\max(S^-_t, g_t) > \kappa\), at most twice per episode (I\(\to\)II, then II\(\to\)III). After a fire the baseline restarts, detection pauses for a refractory of 24 steps and then settles for at most 40 steps, and PCRP clears its support estimate. Setting `aepd_fire_on_rise=True` also admits \(S^+\). The structure CUSUM on recency and support is off by default.

### PCRP

The default rank is the latest attention row. With history EMA \(\lambda = 0\),

\[
s(j,t) = \alpha_{t,j}.
\]

\(\tau_j\) is still updated when \(\alpha_{t,j} > 1/t\). The sink bonus is \(\sigma = 0\).

Support \(k^\star_t\) is the smallest prefix of the sorted row whose mass reaches the coverage target \(\eta = 0.98\):

\[
k^\star_t = \min\Bigl\{k : \sum_{i=1}^{k} \alpha_{(i)} \ge \eta\Bigr\},
\qquad
\bar k_t = 0.80\,\bar k_{t-1} + 0.20\,k^\star_t.
\]

Live HBM residency follows that support and treats \(M_{\max}\) as a cap:

\[
m_t = \min\bigl(M_{\max},\; \lceil m^{\mathrm{fb}}_t\,\bar k_t\rceil\bigr).
\]

The feedback margin starts at \(m^{\mathrm{fb}} = 1\). Let \(c_{t-1}\) be the mass of the previous keep-set on the current row. Then

\[
m^{\mathrm{fb}}_t =
\begin{cases}
\min\bigl(1.8,\; m^{\mathrm{fb}}_{t-1}\,\eta / c_{t-1}\bigr) & c_{t-1} < \eta,\\
\max\bigl(1,\; 0.995\,m^{\mathrm{fb}}_{t-1}\bigr) & c_{t-1} \ge \eta.
\end{cases}
\]

\(M_{\max}\) itself is

\[
M_{\max} = \min\bigl(\lfloor 0.45\,S\rfloor,\; \lfloor 0.90\,H_{\mathrm{free}}/b\rfloor,\; \lfloor B_{\mathrm{iso}}/b\rfloor\bigr),
\]

where \(S\) is sequence length, \(b\) is fp16 KV bytes per token, and the last two clips apply when those limits are set.

The recency mix remains available with `pcrp_rank_mass=False`:

\[
s_\phi(j,t) = \mu_\phi\,h_j + (1-\mu_\phi)\,\tilde r_j + \sigma\,\mathbf{1}[\mathrm{sink}(j)],
\qquad
\tilde r_j = r_j\cdot\frac{\sum_i h_i}{\sum_i r_i},
\qquad
r_j = e^{-\gamma(t-\tau_j)},
\]

with \(\gamma = -\ln 0.97\) and phase weights \(\mu = (0.85, 0.50, 0.15)\). The fixed budgets \(m_\phi = \lfloor \rho_\phi M_{\max}\rfloor\), \(\rho = (1.00, 0.55, 0.25)\), apply only when `pcrp_adaptive_budget=False`.

### Aging and recoverability

A phase change updates cold precision. The recoverability window is the same in every phase:

\[
A_\phi = 3W = 60 \qquad (\phi = \mathrm{I},\mathrm{II},\mathrm{III}).
\]

A token leaves HBM when it falls outside the top \(m_t\). It stays on the CPU tier for the dwell \(W\), then moves to NVMe. It is evicted only after its NVMe residence exceeds \(A_\phi\). Cold tokens can be re-promoted.

| Phase \(\phi\) | HBM budget | HBM\(\to\)CPU | CPU\(\to\)NVMe | CPU dwell | NVMe\(\to\)evict |
|----------------|------------|---------------|----------------|-----------|------------------|
| I | \(m_t \le M_{\max}\) | fp16\(\to\)int8 | int8\(\to\)int4 | \(W\) | \(A_\phi = 3W\) |
| II | \(m_t \le M_{\max}\) | fp16\(\to\)int8 | int8\(\to\)int4 | \(W\) | \(A_\phi = 3W\) |
| III | \(m_t \le M_{\max}\) | fp16\(\to\)int4 | int4\(\to\)int2 | \(W\) | \(A_\phi = 3W\) |

Python, the GPU controller and the C++ block manager all use this \(3W\) window. A token remains recoverable for \(3W\) steps after it enters NVMe, including after a phase change.

### PPM

Predictors share \(f_t = (\hat E_t, \Delta\hat E_t, \xi_t, \sigma^2_t)\) over a history of \(W_h = 50\), where \(\xi_t = \max(S^-_t, g_t)\) is the score AEPD compares with \(\kappa\). The default LSTM-lite / GRU-lite width is \(h = 32\); the MLP width is 64. Threshold-CUSUM uses \(\kappa_{\mathrm{pf}} = 0.6\,\kappa\). Prefetch candidates are

\[
F_t = \mathrm{top}\text{-}K_{j\notin\mathrm{HBM}}\, s(j,\, t+W),
\]

and each step is capped at \(0.3\) of peak PCIe bandwidth.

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
MemFlow/
├── memflow/        Python controllers, policy, and evaluation
├── csrc/           CUDA kernels and C++ control plane
├── scripts/        recording, figures, benches, energy, profiling
├── experiments/    numbered experiment suite
└── tests/
```

### `memflow/` — policy and controllers

| Path | Role |
|------|------|
| `gpu.py` | Tensorized GPU controller: AEPD → PCRP → PPM |
| `controller.py` | CPU reference controller |
| `cache.py` | KV cache state around the reference controller |
| `config.py` | Phases, tiers, and default hyperparameters |
| `phase.py` | AEPD |
| `retention.py` | PCRP ranking, support budget, and aging |
| `prefetch.py` | PPM manager |
| `predictors.py` | LSTM-lite, GRU-lite, MLP, HMM, Threshold-CUSUM, Fixed-W |
| `tiers.py` | Packed host arenas and quantization |
| `cuda_ext.py`, `jit.py` | Extension loader and JIT fallback |

### `memflow/` — integration and measurement

| Path | Role |
|------|------|
| `integration/` | HuggingFace attention hook and vLLM-style block manager |
| `serving/` | DuoAttention composition and beam-shared phase |
| `eval/` | Trace replay, LongBench / RULER / SCROLLS, baselines |
| `energy/` | Cluster mJ/token and cost per million tokens |
| `profiling/` | Roofline, bandwidth sweep, Nsight helpers |
| `examples/` | Decode demo and PPM calibration |

### `csrc/` — native control plane

| Path | Role |
|------|------|
| `cuda/entropy_kernel.cu` | \(E_t = \bar H_t / \log t\), including the fused logits path |
| `cuda/cusum_kernel.cu` | Device EMA and CUSUM update |
| `cuda/pcrp_kernel.cu` | Device scores and tier aging |
| `cuda/quantize_kernel.cu` | fp16 → int8 / int4 / int2 |
| `cuda/kv_gather_kernel.cu` | Materialize HBM-resident rows |
| `cpp/aepd.cpp`, `cpp/entropy_cpu.cpp` | CPU AEPD and entropy references |
| `cpp/block_manager.cpp` | CPU block manager: rank, tier moves, NVMe age \(3W\) |
| `cpp/prefetch.cpp` | Async H2D, queue depth 8 |
| `cpp/bindings.cpp` | `memflow._C` |
| `include/memflow/` | Shared host and device headers |

### Tooling

| Path | Role |
|------|------|
| `scripts/record_traces.py` | Record attention traces |
| `scripts/make_figures.py` | Replay figures and `summary.json` |
| `scripts/run_benchmarks.py` | LongBench / RULER / SCROLLS |
| `scripts/run_energy.py` | Energy and cost model |
| `scripts/run_bw_sweep.py`, `scripts/run_nsight.sh` | Bandwidth and Nsight |
| `scripts/build_cuda.sh` | CUDA extension build |
| `experiments/` | Numbered suite (`python -m experiments.run`) |
| `tests/` | Controller, AEPD, PCRP, and protocol tests |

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
