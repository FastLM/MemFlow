"""GPU-oriented MemFlow control plane: device-resident AEPD → PCRP → PPM.

This is the GPU-facing counterpart of :class:`memflow.MemFlowController`.
The sense–decide–act loop of the paper runs entirely on the accelerator:

* **Sense** — the fused entropy kernel reduces attention maps to ``E_t`` as a
  *device scalar*; no per-step host read-back.
* **Decide** — AEPD's EMA + CUSUM state and PCRP's token state
  (``cum_attn``, ``last_hit``, ``tier``, ``is_sink``) live in flat device
  arrays; the phase label is consumed by the scoring/aging kernels directly
  from device memory. Per-step host work is a handful of kernel launches.
* **Act** — PPM features are mirrored to pinned host memory with a
  non-blocking copy (polled one step later, far inside the W=20-step
  horizon); prefetch DMA is issued on dedicated copy streams under the
  ``B_pf ≤ 0.3 · B_PCIe`` cap via the C++ ``AsyncPrefetchManager``.

Tier bytes: demoted blocks are quantized on device (int8/int4/int2 kernel)
and moved D2H into pinned CPU-tier slots on a side stream; NVMe spill is
accounted byte-for-byte (interface-compatible with a vLLM block mover).
When no KV tensors are supplied the controller runs in control-plane-only
mode: identical policy decisions and telemetry, KV payloads omitted.

Requires the CUDA extension (``MEMFLOW_BUILD_CUDA=1``); use
:class:`memflow.MemFlowController` for the CPU reference path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from memflow import cuda_ext
from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.prefetch import PrefetchOrder, ProactivePrefetchManager
from memflow.tiers import bytes_per_token_kv

# QuantTier ids matching csrc (common.h / pcrp_kernel.cu).
_TIER_ID = {
    QuantTier.HBM_FP16: 0,
    QuantTier.CPU_INT8: 1,
    QuantTier.NVME_INT4: 2,
    QuantTier.NVME_INT2: 3,
    QuantTier.EVICTED: 4,
}
_ID_TIER = {v: k for k, v in _TIER_ID.items()}
_TIER_BYTES_SCALE = {0: 1.0, 1: 0.5, 2: 0.25, 3: 0.125, 4: 0.0}

# AEPD state header indices (keep in sync with cusum_gpu.h).
_HDR_EMA = 0
_HDR_DELTA = 11
_HDR_G = 4
_HDR_SIGMA2 = 12
_HDR_PHASE = 8
_HDR_TRANSITIONS = 9
_HDR_FIRED = 10
_HDR_E_RAW = 13
_HEADER_LEN = 16


@dataclass
class GpuStepTrace:
    """Per-decode-step telemetry (host mirror; may lag the device by ≤1 step)."""

    step: int
    phase: GenerationPhase
    entropy: float
    phase_fired: bool
    budget: int
    hbm_tokens: int
    prefetch: Optional[PrefetchOrder] = None


class _PinnedTelemetry:
    """Double-buffered pinned mirror of the AEPD header + completion events."""

    def __init__(self, device: torch.device, n_slots: int = 2) -> None:
        self.slots = [
            torch.zeros(_HEADER_LEN, dtype=torch.float32, pin_memory=True)
            for _ in range(n_slots)
        ]
        self.events: List[Optional[torch.cuda.Event]] = [None] * n_slots
        self.stream = torch.cuda.Stream(device=device)
        self._next = 0

    def enqueue(self, state: torch.Tensor) -> None:
        i = self._next
        self._next = (self._next + 1) % len(self.slots)
        with torch.cuda.stream(self.stream):
            self.slots[i].copy_(state[:_HEADER_LEN], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        self.events[i] = ev

    def poll(self) -> Optional[np.ndarray]:
        """Newest completed header snapshot, or None if none ready."""
        best: Optional[np.ndarray] = None
        for i, ev in enumerate(self.events):
            if ev is not None and ev.query():
                best = self.slots[i].numpy().copy()
                self.events[i] = None
        return best


class GpuMemFlowController:
    """Device-resident MemFlow controller (AEPD → PCRP → PPM on GPU)."""

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        *,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: str = "cuda",
        ppm_weights: Optional[str] = None,
    ) -> None:
        if not cuda_ext.has_gpu_control_plane():
            raise RuntimeError(
                "GPU control plane unavailable: build the CUDA extension "
                "(MEMFLOW_BUILD_CUDA=1 pip install -e . --no-build-isolation) "
                "on a CUDA host, or use MemFlowController (CPU reference)."
            )
        self.cfg = config or MemFlowConfig()
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.cfg.bytes_per_token_fp16 = bytes_per_token_kv(
            num_layers, num_kv_heads, head_dim
        )

        cfg = self.cfg
        f32 = dict(dtype=torch.float32, device=self.device)
        i32 = dict(dtype=torch.int32, device=self.device)
        # Phase-conditioned tables (indexed by phase - 1), device-resident.
        self.mu_tab = torch.tensor(
            [cfg.mu[GenerationPhase.CONTEXT_SCAN],
             cfg.mu[GenerationPhase.REASONING],
             cfg.mu[GenerationPhase.SYNTHESIS]], **f32)
        self.budget_frac_tab = torch.tensor(
            [cfg.budget_frac[GenerationPhase.CONTEXT_SCAN],
             cfg.budget_frac[GenerationPhase.REASONING],
             cfg.budget_frac[GenerationPhase.SYNTHESIS]], **f32)
        aging = cfg.aging
        self.hbm_to_cpu_tab = torch.tensor(
            [_TIER_ID[aging[GenerationPhase.CONTEXT_SCAN].hbm_to_cpu],
             _TIER_ID[aging[GenerationPhase.REASONING].hbm_to_cpu],
             _TIER_ID[aging[GenerationPhase.SYNTHESIS].hbm_to_cpu]], **i32)
        self.cpu_to_nvme_tab = torch.tensor(
            [_TIER_ID[aging[GenerationPhase.CONTEXT_SCAN].cpu_to_nvme],
             _TIER_ID[aging[GenerationPhase.REASONING].cpu_to_nvme],
             _TIER_ID[aging[GenerationPhase.SYNTHESIS].cpu_to_nvme]], **i32)
        self.age_limit_tab = torch.tensor(
            [cfg.nvme_evict_age(GenerationPhase.CONTEXT_SCAN),
             cfg.nvme_evict_age(GenerationPhase.REASONING),
             cfg.nvme_evict_age(GenerationPhase.SYNTHESIS)], **i32)

        self.aepd_state = cuda_ext.aepd_state_new(cfg.aepd_trailing_mean_window)
        self.ppm = ProactivePrefetchManager(cfg, device=str(self.device))
        if ppm_weights:
            self.ppm.load_weights(ppm_weights)
        self.telemetry = _PinnedTelemetry(self.device)

        self._capacity = 0
        self._prompt_len = 0
        self._step = 0
        self._m_max_tokens = 1
        self.traces: List[GpuStepTrace] = []
        self._last_header: Optional[np.ndarray] = None
        # Optional KV payload pools (allocated lazily on first append).
        self._k_pool: Optional[torch.Tensor] = None
        self._v_pool: Optional[torch.Tensor] = None
        self._pinned_qk: Optional[torch.Tensor] = None
        self._pinned_qv: Optional[torch.Tensor] = None
        self._pinned_scale: Optional[torch.Tensor] = None
        self._copy_stream = torch.cuda.Stream(device=self.device)
        self.nvme_bytes: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # State allocation
    # ------------------------------------------------------------------

    def _alloc_state(self, capacity: int) -> None:
        f32 = dict(dtype=torch.float32, device=self.device)
        i32 = dict(dtype=torch.int32, device=self.device)
        evicted = _TIER_ID[QuantTier.EVICTED]
        self.cum_attn = torch.zeros(capacity, **f32)
        self.last_hit = torch.zeros(capacity, **i32)
        self.tier = torch.full(capacity, evicted, **i32)
        self.tier_enter = torch.zeros(capacity, **i32)
        self.is_sink = torch.zeros(capacity, dtype=torch.uint8, device=self.device)
        self._capacity = capacity

    def _ensure_capacity(self, need: int) -> None:
        if need <= self._capacity:
            return
        new_cap = max(need, max(2 * self._capacity, 1024))
        old = getattr(self, "cum_attn", None)
        if old is None:
            self._alloc_state(new_cap)
            return
        evicted = _TIER_ID[QuantTier.EVICTED]
        for name, fill in (("cum_attn", 0), ("last_hit", 0),
                           ("tier", evicted), ("tier_enter", 0),
                           ("is_sink", 0)):
            t = getattr(self, name)
            grown = torch.full((new_cap,), fill, dtype=t.dtype, device=t.device)
            grown[: self._capacity] = t
            setattr(self, name, grown)
        self._capacity = new_cap

    def reset(self) -> None:
        self._alloc_state(max(self._capacity, 1024))
        self.aepd_state = cuda_ext.aepd_state_new(
            self.cfg.aepd_trailing_mean_window)
        self.ppm.reset()
        self.traces.clear()
        self.nvme_bytes.clear()
        self._mirrored_cpu: set = set()
        self._prompt_len = 0
        self._step = 0
        self._last_header = None

    # ------------------------------------------------------------------
    # Prefill / decode
    # ------------------------------------------------------------------

    def on_prefill(self, prompt_len: int, *, gen_len_hint: int = 0, **_: Any) -> None:
        # Fresh episode: clear token state, AEPD state, and PPM history.
        self._alloc_state(max(self._capacity, prompt_len + max(gen_len_hint, 0) + 1, 1024))
        self.aepd_state = cuda_ext.aepd_state_new(
            self.cfg.aepd_trailing_mean_window)
        self.ppm.reset()
        self.traces.clear()
        self.nvme_bytes.clear()
        self._mirrored_cpu: set = set()
        self._last_header = None
        self._ensure_capacity(prompt_len + max(gen_len_hint, 0) + 1)
        self._prompt_len = prompt_len
        self._step = prompt_len
        hbm = _TIER_ID[QuantTier.HBM_FP16]
        self.tier[:prompt_len] = hbm
        self.tier_enter[:prompt_len] = 0
        self.is_sink[: self.cfg.num_sink_tokens] = 1

        if self.cfg.m_max_tokens is not None:
            m_max = self.cfg.m_max_tokens
        else:
            # Paper default: M_max = 0.45 × Full-KV bytes, clipped by free HBM.
            m_max = int(self.cfg.m_max_fullkv_frac * prompt_len)
            free_b, _ = torch.cuda.mem_get_info(self.device)
            hbm_clip = int(
                free_b * self.cfg.m_max_free_hbm_frac
                / max(self.cfg.bytes_per_token_fp16, 1.0)
            )
            m_max = max(1, min(m_max, hbm_clip))
        self._m_max_tokens = max(1, m_max)
        self.ppm.on_prefill(prompt_len)

    def _append_slot(self, pos: int, step: int) -> None:
        """Bring the newly generated token's slot into the resident set."""
        self._ensure_capacity(pos + 1)
        self.tier[pos] = _TIER_ID[QuantTier.HBM_FP16]
        self.tier_enter[pos] = step
        self.last_hit[pos] = step

    @torch.no_grad()
    def on_decode_step(
        self,
        step: int,
        attn_probs: torch.Tensor | np.ndarray,
        *,
        new_key: Optional[torch.Tensor] = None,
        new_value: Optional[torch.Tensor] = None,
        token_id: Optional[int] = None,
    ) -> GpuStepTrace:
        """One decode step, fully device-resident sense–decide–act.

        ``attn_probs``: (L, H, t) attention masses for the prefix (CUDA or
        host; host inputs are copied once). Returns pipelined telemetry.
        """
        cfg = self.cfg
        if isinstance(attn_probs, np.ndarray):
            attn = torch.from_numpy(np.asarray(attn_probs))
        else:
            attn = attn_probs
        if not attn.is_cuda:
            attn = attn.to(self.device, non_blocking=True)
        attn = attn.detach().float().contiguous()

        t = int(step)
        self._ensure_capacity(t)
        self._append_slot(t - 1, t)
        if new_key is not None and new_value is not None:
            self._ingest_kv(t - 1, new_key, new_value)

        # --- Sense: fused entropy → device CUSUM (AEPD) ---
        e_t = cuda_ext.attention_entropy_device(attn, t)
        cuda_ext.aepd_update_device(
            e_t, self.aepd_state, t,
            kappa=cfg.aepd_kappa, delta0=cfg.aepd_delta0, beta=cfg.aepd_beta,
            max_transitions=cfg.aepd_max_transitions,
            sigma2_var_window=cfg.ppm_var_window,
        )

        # --- Decide: PCRP scoring + aging on device ---
        mass = _reduce_mass(attn)  # [t] float32 CUDA
        cuda_ext.pcrp_observe(mass, self.cum_attn[:t], self.last_hit[:t], t)
        phase_dev = self.aepd_state[_HDR_PHASE:_HDR_PHASE + 1]
        scores = cuda_ext.pcrp_score(
            self.cum_attn[:t], self.last_hit[:t], self.tier[:t],
            self.is_sink[:t], phase_dev, self.mu_tab,
            cfg.recency_gamma, cfg.sink_bonus, t,
        )
        order = torch.argsort(scores, descending=True)
        phase_idx = (phase_dev.long() - 1).clamp(0, 2)  # [1] device index
        frac = self.budget_frac_tab.index_select(0, phase_idx)
        k_max_dev = (frac * float(self._m_max_tokens)).to(torch.int32)
        cuda_ext.pcrp_age(
            order, k_max_dev, self.tier[:t], self.tier_enter[:t],
            phase_dev, t, self.hbm_to_cpu_tab, self.cpu_to_nvme_tab,
            self.age_limit_tab,
        )

        # --- Act: mirror header to pinned host, pipelined PPM decision ---
        self.telemetry.enqueue(self.aepd_state)
        header = self.telemetry.poll()
        if header is not None:
            self._last_header = header
        order_out = self._ppm_step(header, t)

        trace = self._make_trace(t, header, order_out)
        self.traces.append(trace)
        self._step = t
        return trace

    # ------------------------------------------------------------------
    # PPM (host-pipelined; DMA on copy streams)
    # ------------------------------------------------------------------

    def _ppm_step(
        self,
        header: Optional[np.ndarray],
        step: int,
    ) -> Optional[PrefetchOrder]:
        if header is None:
            return None
        cfg = self.cfg
        f_t = np.array(
            [header[_HDR_EMA], header[_HDR_DELTA], header[_HDR_G],
             header[_HDR_SIGMA2]],
            dtype=np.float32,
        )
        self.ppm.push_features(f_t, step=step)
        fired = bool(header[_HDR_FIRED] > 0.5)
        phase = GenerationPhase(int(header[_HDR_PHASE]))
        if fired:
            self.ppm.on_phase_fire(step, phase)
            self._sync_tier_bytes(step)  # reconcile KV payloads at boundaries

        prob = self.ppm.transition_probability()
        if prob < cfg.ppm_transition_threshold:
            if prob < 0.25:
                self.ppm.release_staging()
            if fired:
                self._commit_staging(step)
            return None

        next_phase = ProactivePrefetchManager.NEXT_PHASE[phase]
        if next_phase == phase:
            return None
        order = self._issue_prefetch(step, phase, next_phase, prob)
        if fired:
            self._commit_staging(step)
        return order

    def _commit_staging(self, step: int) -> List[int]:
        """Promote staged tokens to HBM on device when a transition commits."""
        staged = sorted(self.ppm.state.staging)
        if staged:
            idx = torch.tensor(staged, dtype=torch.long, device=self.device)
            self.tier[idx] = _TIER_ID[QuantTier.HBM_FP16]
            self.tier_enter[idx] = int(step)
        self.ppm.state.staging.clear()
        return staged

    @torch.no_grad()
    def _issue_prefetch(
        self,
        step: int,
        phase: GenerationPhase,
        next_phase: GenerationPhase,
        prob: float,
    ) -> Optional[PrefetchOrder]:
        """Candidate set F_t = top-K cold tokens under next phase's score."""
        t = int(step)
        cold_mask = (
            (self.tier[:t] == _TIER_ID[QuantTier.CPU_INT8])
            | (self.tier[:t] == _TIER_ID[QuantTier.NVME_INT4])
            | (self.tier[:t] == _TIER_ID[QuantTier.NVME_INT2])
        )
        if not bool(cold_mask.any()):
            return None
        next_dev = torch.tensor(
            [float(int(next_phase))], dtype=torch.float32, device=self.device)
        scores = cuda_ext.pcrp_score(
            self.cum_attn[:t], self.last_hit[:t], self.tier[:t],
            self.is_sink[:t], next_dev, self.mu_tab,
            self.cfg.recency_gamma, self.cfg.sink_bonus,
            t + self.cfg.ppm_horizon,
        )
        scores = scores.masked_fill(~cold_mask, -1e30)
        k = min(self.cfg.ppm_prefetch_k, int(cold_mask.sum()))
        top = torch.topk(scores, k).indices
        # Prefetch issue is off the decode critical path; one sync to program
        # the DMA queue, then copies proceed asynchronously.
        token_ids = [int(i) for i in top.cpu().tolist()]
        if not token_ids:
            return None
        self.ppm.state.staging = set(token_ids)
        order = PrefetchOrder(
            step=step,
            predicted_phase=next_phase,
            token_ids=token_ids,
            probability=float(prob),
            bytes_estimate=len(token_ids) * self.cfg.bytes_per_token_fp16,
            predictor=str(self.cfg.ppm_predictor),
        )
        self.ppm.state.last_order = order
        self._enqueue_prefetch_dma(token_ids)
        return order

    # ------------------------------------------------------------------
    # KV payload movement (optional; real DMA for the CPU tier)
    # ------------------------------------------------------------------

    def _ensure_pools(self, like: torch.Tensor) -> None:
        if self._k_pool is not None:
            return
        shape = (self._capacity, self.num_layers, self.num_kv_heads,
                 self.head_dim)
        self._k_pool = torch.zeros(shape, dtype=torch.float16, device=self.device)
        self._v_pool = torch.zeros(shape, dtype=torch.float16, device=self.device)
        self._pinned_qk = torch.zeros(shape, dtype=torch.int8, pin_memory=True)
        self._pinned_qv = torch.zeros(shape, dtype=torch.int8, pin_memory=True)
        self._pinned_scale = torch.zeros((self._capacity, 2),
                                         dtype=torch.float32, pin_memory=True)

    def _grow_pools(self, need: int) -> None:
        if self._k_pool is None or need <= self._k_pool.shape[0]:
            return
        new_cap = max(need, 2 * self._k_pool.shape[0])
        for name in ("_k_pool", "_v_pool", "_pinned_qk", "_pinned_qv"):
            t = getattr(self, name)
            if t.is_pinned():
                grown = torch.zeros((new_cap, *t.shape[1:]), dtype=t.dtype,
                                    pin_memory=True)
            else:
                grown = torch.zeros((new_cap, *t.shape[1:]), dtype=t.dtype,
                                    device=t.device)
            grown[: t.shape[0]] = t
            setattr(self, name, grown)
        scale = torch.zeros((new_cap, 2), dtype=torch.float32, pin_memory=True)
        scale[: self._pinned_scale.shape[0]] = self._pinned_scale
        self._pinned_scale = scale

    def _ingest_kv(self, pos: int, key: torch.Tensor, value: torch.Tensor) -> None:
        self._ensure_pools(key)
        self._grow_pools(pos + 1)
        assert self._k_pool is not None and self._v_pool is not None
        self._k_pool[pos] = key.detach().to(self.device).half()
        self._v_pool[pos] = value.detach().to(self.device).half()

    @torch.no_grad()
    def _sync_tier_bytes(self, step: int) -> None:
        """Mirror tier decisions onto KV payloads (quantize + async D2H).

        Called at phase fires and from ``summary()`` — never on the per-step
        critical path — so the decode loop stays host-sync-free. Blocks that
        landed on the CPU tier since the last sync are quantized on device
        and copied to pinned host slots on a side stream; NVMe residency is
        accounted byte-for-byte. No-op in control-plane-only mode.
        """
        if self._k_pool is None or cuda_ext._C is None:
            return
        assert self._pinned_qk is not None and self._pinned_qv is not None
        t = min(int(step), self._k_pool.shape[0])
        tiers = self.tier[:t].cpu()  # one sync, off the decode critical path
        cpu_ids = (tiers == _TIER_ID[QuantTier.CPU_INT8]).nonzero().flatten()
        mirrored = getattr(self, "_mirrored_cpu", set())
        todo = [int(i) for i in cpu_ids.tolist() if int(i) not in mirrored]
        with torch.cuda.stream(self._copy_stream):
            for tid in todo:
                qk, qv, sk, sv, _ = cuda_ext.quantize_kv(
                    self._k_pool[tid].float(), self._v_pool[tid].float(), bits=8)
                self._pinned_qk[tid].copy_(qk, non_blocking=True)
                self._pinned_qv[tid].copy_(qv, non_blocking=True)
                self._pinned_scale[tid, 0] = sk
                self._pinned_scale[tid, 1] = sv
                mirrored.add(tid)
        nvme_ids = (
            (tiers == _TIER_ID[QuantTier.NVME_INT4])
            | (tiers == _TIER_ID[QuantTier.NVME_INT2])
        ).nonzero().flatten()
        b = self.cfg.bytes_per_token_fp16
        self.nvme_bytes = {
            int(i): int(b * _TIER_BYTES_SCALE[int(tiers[i])])
            for i in nvme_ids.tolist()
        }
        self._mirrored_cpu = mirrored - set(nvme_ids.tolist())

    def _enqueue_prefetch_dma(self, token_ids: Sequence[int]) -> None:
        """H2D staging of pinned CPU-tier blocks via AsyncPrefetchManager."""
        if self._pinned_qk is None or cuda_ext._C is None:
            return
        if getattr(self, "_pf_mgr", None) is None:
            self._pf_mgr = cuda_ext.make_prefetch_manager(
                queue_depth=8, pcie_cap_frac=self.cfg.ppm_pcie_cap_frac)
        mgr = self._pf_mgr
        if mgr is None:
            return
        bytes_per_token = int(self._pinned_qk[0].numel())
        host_ptrs: List[int] = []
        dev_ptrs: List[int] = []
        staging = torch.empty(
            (len(token_ids), *self._pinned_qk.shape[1:]),
            dtype=torch.int8, device=self.device)
        for i, tid in enumerate(token_ids):
            host_ptrs.append(self._pinned_qk[tid].data_ptr())
            dev_ptrs.append(staging[i].data_ptr())
        mgr.enqueue(0, cuda_ext._C.Phase.REASONING, 1.0,
                    list(token_ids), host_ptrs, dev_ptrs, bytes_per_token)
        self._staging_buf = staging  # keep alive until commit

    # ------------------------------------------------------------------
    # Telemetry / inspection
    # ------------------------------------------------------------------

    def _make_trace(
        self,
        step: int,
        header: Optional[np.ndarray],
        order: Optional[PrefetchOrder],
    ) -> GpuStepTrace:
        if header is None:
            header = self._last_header
        if header is None:
            phase = GenerationPhase.CONTEXT_SCAN
            entropy = 0.0
            fired = False
        else:
            phase = GenerationPhase(int(header[_HDR_PHASE]))
            entropy = float(header[_HDR_E_RAW])
            fired = bool(header[_HDR_FIRED] > 0.5)
        frac = self.cfg.budget_frac[phase]
        budget = max(1, int(self._m_max_tokens * frac))
        return GpuStepTrace(
            step=step,
            phase=phase,
            entropy=entropy,
            phase_fired=fired,
            budget=budget,
            hbm_tokens=min(budget, step),
            prefetch=order,
        )

    @torch.no_grad()
    def retained_positions(self) -> List[int]:
        """HBM-resident token indices (synchronizes; use outside the loop)."""
        t = max(self._step, 1)
        hbm = (self.tier[:t] == _TIER_ID[QuantTier.HBM_FP16]).nonzero()
        return [int(i) for i in hbm.flatten().cpu().tolist()]

    @torch.no_grad()
    def attention_mask_over_prefix(self, seq_len: int) -> torch.Tensor:
        mask = torch.zeros(seq_len, dtype=torch.bool)
        keep = self.retained_positions()
        if keep:
            idx = torch.tensor([i for i in keep if i < seq_len],
                               dtype=torch.long)
            mask[idx] = True
        mask[: self.cfg.num_sink_tokens] = True
        return mask

    @property
    def phase(self) -> GenerationPhase:
        if self._last_header is None:
            return GenerationPhase.CONTEXT_SCAN
        return GenerationPhase(int(self._last_header[_HDR_PHASE]))

    @property
    def cache(self) -> "GpuMemFlowController":  # API parity with CPU controller
        return self

    @torch.no_grad()
    def summary(self) -> Dict[str, float]:
        """Exact tier census (one sync; call outside the decode loop)."""
        self._sync_tier_bytes(max(self._step, 1))
        t = max(self._step, 1)
        tiers = self.tier[:t].cpu()
        b = self.cfg.bytes_per_token_fp16
        out: Dict[str, float] = {}
        hbm_tokens = 0
        for tid, tier_enum in _ID_TIER.items():
            n = int((tiers == tid).sum())
            out[tier_enum.value] = n * b * _TIER_BYTES_SCALE[tid]
            if tid == _TIER_ID[QuantTier.HBM_FP16]:
                hbm_tokens = n
        out["hbm_tokens"] = float(hbm_tokens)
        out["transitions"] = float(
            self._last_header[_HDR_TRANSITIONS] if self._last_header is not None else 0
        )
        out["steps"] = float(len(self.traces))
        return out

    def stats(self) -> Dict[str, float]:
        return self.summary()

    # ------------------------------------------------------------------
    # Synthetic demo episode (mirrors the CPU controller)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_synthetic_episode(
        self,
        prompt_len: int,
        gen_len: int,
        *,
        entropy_schedule: Optional[Sequence[float]] = None,
        seed: int = 0,
    ) -> List[GpuStepTrace]:
        from memflow.controller import (
            _default_entropy_schedule,
            _phase_from_progress,
            _synthetic_attention,
        )

        rng = np.random.default_rng(seed)
        self.on_prefill(prompt_len, gen_len_hint=gen_len)
        if entropy_schedule is None:
            entropy_schedule = _default_entropy_schedule(gen_len)

        traces: List[GpuStepTrace] = []
        for i in range(gen_len):
            step = prompt_len + i + 1
            attn = _synthetic_attention(
                step,
                float(entropy_schedule[i]),
                phase_hint=_phase_from_progress(i, gen_len),
                rng=rng,
                num_layers=self.num_layers,
                num_heads=self.num_kv_heads,
            )
            tr = self.on_decode_step(step, attn, token_id=prompt_len + i)
            traces.append(tr)
        # Drain pipelined telemetry for final stats.
        torch.cuda.synchronize(self.device)
        tail = self.telemetry.poll()
        if tail is not None:
            self._last_header = tail
        return traces


def _reduce_mass(attn: torch.Tensor) -> torch.Tensor:
    """Mean attention mass over layers/heads → length-t device vector."""
    if attn.dim() == 1:
        return attn.contiguous()
    if attn.dim() == 2:
        return attn.mean(dim=0).contiguous()
    return attn.mean(dim=(0, 1)).contiguous()
