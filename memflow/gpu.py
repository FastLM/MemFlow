"""Tensorized MemFlow controller for GPU decode loops.

AEPD, PCRP scoring/aging and PPM candidate selection run on flat device
tensors. When the CUDA extension is built the fused kernels are used;
otherwise the same semantics run as vectorized PyTorch ops on any device
(CUDA, MPS or CPU), which keeps the path testable without a GPU.

Data plane (only when K/V are supplied):
  * HBM: a fixed pool of ``M_max`` fp16 slots, so residency is physically
    bounded.
  * CPU / NVMe: bit-packed int8/int4/int2 rows with per-head scales, held in
    host memory. NVMe is a separate host arena (no disk I/O).
  * Prefetch: packed rows are copied into a device staging buffer on a side
    CUDA stream and consumed when PCRP promotes them.

Without K/V the controller runs in accounting-only mode.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from memflow import cuda_ext
from memflow.config import GenerationPhase, MemFlowConfig, QuantTier
from memflow.phase import AttentionEntropyPhaseDetector, PhaseEvent
from memflow.predictors import PredictorKind, TransitionPredictor, build_predictor
from memflow.prefetch import PrefetchOrder
from memflow.tiers import bytes_per_token_kv

# Tier ids shared with csrc/include/memflow/common.h
TIER_ID: Dict[QuantTier, int] = {
    QuantTier.HBM_FP16: 0,
    QuantTier.CPU_INT8: 1,
    QuantTier.NVME_INT4: 2,
    QuantTier.NVME_INT2: 3,
    QuantTier.EVICTED: 4,
    QuantTier.CPU_INT4: 5,
}
ID_TIER = {v: k for k, v in TIER_ID.items()}
_HBM, _C8, _N4, _N2, _EV, _C4 = 0, 1, 2, 3, 4, 5
_SCALE = [ID_TIER[i].bits / 16.0 for i in range(6)]
_PHASES = list(GenerationPhase)


# ---------------------------------------------------------------------------
# Bit-packed quantization
# ---------------------------------------------------------------------------


def pack_kv(x: torch.Tensor, bits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[N, G, D]`` per group and bit-pack to ``[N, bytes]`` uint8."""
    x = x.float()
    levels = (1 << bits) - 1
    half = levels / 2.0
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / half
    q = torch.round(x / scale + half).clamp_(0, levels).to(torch.uint8)
    q = q.reshape(x.shape[0], -1)
    per = 8 // bits
    if per > 1:
        pad = (-q.shape[1]) % per
        if pad:
            q = torch.nn.functional.pad(q, (0, pad))
        q = q.reshape(q.shape[0], -1, per).to(torch.int32)
        shifts = torch.arange(per, device=q.device, dtype=torch.int32) * bits
        q = (q << shifts).sum(-1).to(torch.uint8)
    return q, scale.squeeze(-1)


def unpack_kv(
    q: torch.Tensor, scale: torch.Tensor, bits: int, group: int
) -> torch.Tensor:
    """Inverse of :func:`pack_kv`; returns fp16 ``[N, G, D]``."""
    n, groups = scale.shape
    per = 8 // bits
    if per > 1:
        shifts = torch.arange(per, device=q.device, dtype=torch.int32) * bits
        q = ((q.to(torch.int32).unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).reshape(n, -1)
    q = q[:, : groups * group].reshape(n, groups, group).float()
    half = ((1 << bits) - 1) / 2.0
    return ((q - half) * scale.unsqueeze(-1)).to(torch.float16)


class _Arena:
    """Growable host arena of packed rows for one cold tier."""

    def __init__(self, bits: int, groups: int, group: int, pin: bool) -> None:
        self.bits, self.groups, self.group, self.pin = bits, groups, group, pin
        self.row_bytes = math.ceil(groups * group * bits / 8)
        self.q = torch.empty(0, self.row_bytes, dtype=torch.uint8)
        self.s = torch.empty(0, groups)
        self.free: List[int] = []

    def _grow(self, need: int) -> None:
        old = self.q.shape[0]
        new = max(64, 2 * old, old + need)
        q = torch.empty(new, self.row_bytes, dtype=torch.uint8, pin_memory=self.pin)
        s = torch.empty(new, self.groups, pin_memory=self.pin)
        q[:old], s[:old] = self.q, self.s
        self.q, self.s = q, s
        self.free.extend(range(old, new))

    def put(self, x: torch.Tensor) -> List[int]:
        if len(self.free) < x.shape[0]:
            self._grow(x.shape[0] - len(self.free))
        rows = self.free[-x.shape[0] :]
        del self.free[-x.shape[0] :]
        q, s = pack_kv(x, self.bits)
        idx = torch.tensor(rows)
        self.q[idx], self.s[idx] = q.cpu(), s.cpu()
        return rows

    def get(self, rows: Sequence[int], device) -> torch.Tensor:
        idx = torch.tensor(list(rows))
        return unpack_kv(self.q[idx].to(device), self.s[idx].to(device), self.bits, self.group)

    def drop(self, rows: Sequence[int]) -> None:
        self.free.extend(rows)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


@dataclass
class GpuStepTrace:
    step: int
    phase: GenerationPhase
    entropy: float
    phase_fired: bool
    budget: int
    hbm_tokens: int
    prefetch: Optional[PrefetchOrder] = None
    footprint: Dict[str, float] = field(default_factory=dict)
    tier_counts: Dict[str, int] = field(default_factory=dict)
    promoted: int = 0
    prefetch_hits: int = 0
    stall_ms: float = 0.0
    prefetch_bytes: float = 0.0
    pcie_bytes: float = 0.0  # bytes crossing PCIe this step
    nvme_bytes: float = 0.0  # bytes read from / written to NVMe this step


def _auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class GpuMemFlowController:
    """AEPD → PCRP → PPM on device tensors with a bounded HBM slot pool."""

    def __init__(
        self,
        config: Optional[MemFlowConfig] = None,
        *,
        num_layers: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        device: Optional[str] = None,
        predictor: Optional[TransitionPredictor] = None,
        ppm_weights: Optional[str] = None,
        use_kernels: Optional[bool] = None,
        keep_traces: bool = True,
    ) -> None:
        self.cfg = config or MemFlowConfig()
        self.num_layers, self.num_kv_heads, self.head_dim = num_layers, num_kv_heads, head_dim
        self.device = torch.device(device or _auto_device())
        self.bpt = bytes_per_token_kv(num_layers, num_kv_heads, head_dim)
        self.cfg.bytes_per_token_fp16 = self.bpt
        have = self.device.type == "cuda" and cuda_ext.has_gpu_control_plane()
        if use_kernels and not have:
            raise RuntimeError("CUDA control-plane kernels are not available")
        self.use_kernels = have if use_kernels is None else use_kernels
        self.keep_traces = keep_traces

        # Predictors are tiny; running them on the host avoids launch overhead.
        self.predictor = predictor or build_predictor(self.cfg.ppm_predictor, self.cfg)
        if ppm_weights:
            self.predictor.load_state_dict(torch.load(ppm_weights, map_location="cpu", weights_only=True))
        self._miss = [self.cfg.miss_cost_ms(ID_TIER[i]) for i in range(6)]
        self._mu = torch.tensor([self.cfg.mu[p] for p in _PHASES], dtype=torch.float32, device=self.device)
        tabs = [
            [TIER_ID[self.cfg.aging[p].hbm_to_cpu] for p in _PHASES],
            [TIER_ID[self.cfg.aging[p].cpu_to_nvme] for p in _PHASES],
            [self.cfg.nvme_evict_age(p) for p in _PHASES],
        ]
        self._h2c, self._c2n, self._age = tabs
        self._tabs = [torch.tensor(t, dtype=torch.int32, device=self.device) for t in tabs]
        self._stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.reset()

    # -- lifecycle ---------------------------------------------------------

    def reset(self) -> None:
        self.aepd = AttentionEntropyPhaseDetector(self.cfg)
        self.predictor.reset()
        self.traces: List[GpuStepTrace] = []
        self.events: List[PhaseEvent] = []
        self._phase = GenerationPhase.CONTEXT_SCAN
        self._ks_ema = None
        self._margin = 1.0
        self.n = 0
        self.m_max = 0
        self._cap = 0
        self._staged: set = set()
        self._hold_until = -1
        self._staged_kv: Dict[int, torch.Tensor] = {}
        self._stage_event = None
        self._pool: Optional[torch.Tensor] = None
        self._slot: Dict[int, int] = {}
        self._free: List[int] = []
        self._arenas: Dict[int, _Arena] = {}
        self._cold: Dict[int, Tuple[int, int]] = {}
        self._state = None
        if self.use_kernels:
            self._state = cuda_ext.aepd_state_new(self.cfg.aepd_trailing_mean_window).to(self.device)

    def _alloc(self, cap: int) -> None:
        def grow(name, dtype, fill):
            new = torch.full((cap,), fill, dtype=dtype, device=self.device)
            old = getattr(self, name, None)
            if self._cap and old is not None:
                new[: self._cap] = old
            setattr(self, name, new)

        grow("cum_attn", torch.float32, 0.0)
        grow("ema_attn", torch.float32, 0.0)
        grow("last_hit", torch.int32, 0)
        grow("tier", torch.int32, _EV)
        grow("tier_enter", torch.int32, 0)
        grow("is_sink", torch.uint8, 0)
        self._cap = cap

    def on_prefill(
        self,
        prompt_len: int,
        *,
        gen_len_hint: int = 0,
        keys: Optional[torch.Tensor] = None,
        values: Optional[torch.Tensor] = None,
        prefill_attn: Optional[torch.Tensor] = None,
    ) -> None:
        """Start an episode. ``keys``/``values`` are ``[T, L, H_kv, D]``.

        ``prefill_attn`` (``[T]``) optionally seeds cumulative attention from
        the prefill pass, so the first eviction is informed.
        """
        self.reset()
        free = None
        if self.device.type == "cuda":
            free = float(torch.cuda.mem_get_info(self.device)[0])
        self.m_max = self.cfg.resolve_m_max(prompt_len + gen_len_hint, self.bpt, free)
        self._budgets = [max(1, int(self.m_max * self.cfg.budget_frac[p])) for p in _PHASES]
        self._alloc(max(64, prompt_len + max(gen_len_hint, 64)))
        self.n = prompt_len
        self._origin = prompt_len
        pos = torch.arange(1, prompt_len + 1, dtype=torch.int32, device=self.device)
        self.last_hit[:prompt_len] = pos
        self.tier_enter[:prompt_len] = pos
        self.tier[:prompt_len] = _HBM
        self.is_sink[: min(prompt_len, self.cfg.num_sink_tokens)] = 1
        if prefill_attn is not None:
            seed = torch.as_tensor(prefill_attn, dtype=torch.float32).to(self.device)
            self.cum_attn[:prompt_len] = seed
            self.ema_attn[:prompt_len] = seed
            self._origin -= max(0, round(float(self.cum_attn[:prompt_len].sum())))
        self._last_mass = None
        self.predictor.on_prefill(prompt_len)
        self._pending: Dict[int, torch.Tensor] = {}
        if keys is not None and values is not None:
            self._init_pool(keys.shape[1:])
            self._prefill_kv = self._rows(keys, values)
        else:
            self._prefill_kv = None
        # Bound HBM before the first decode attention, using the prefill prior.
        self._retain(prompt_len)

    def _retain(self, step: int) -> None:
        """Score the current resident set and apply the HBM budget."""
        if self.n <= 0:
            return
        mass = self.ema_attn[: self.n].float()
        total = mass.sum()
        mass = mass / total.clamp_min(1e-8) if float(total) > 0 else torch.full_like(mass, 1.0 / self.n)
        self._last_mass = mass
        p = int(self._phase) - 1
        mu = self._effective_mu(p, mass)
        k = self._budget(p, mass)
        if self.n <= k:
            return
        order = torch.argsort(self._scores(p, step, mu), descending=True, stable=True)
        order = self._reserve_recent(order, k)
        self._age_step(order, k, p, step)

    # -- data plane --------------------------------------------------------

    def _init_pool(self, shape) -> None:
        self._shape = tuple(shape)
        self._group = self._shape[-1]
        self._groups = 2 * math.prod(self._shape[:-1])
        self._pool = torch.empty(
            (self.m_max, self._groups, self._group), dtype=torch.float16, device=self.device
        )
        self._free = list(range(self.m_max - 1, -1, -1))
        pin = self.device.type == "cuda"
        self._arenas = {
            i: _Arena(ID_TIER[i].bits, self._groups, self._group, pin) for i in (_C8, _C4, _N4, _N2)
        }

    def _rows(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        k = k.detach().to(self.device, torch.float16).reshape(k.shape[0], -1, self._group)
        v = v.detach().to(self.device, torch.float16).reshape(v.shape[0], -1, self._group)
        return torch.cat([k, v], dim=1)

    def _read(self, toks: Sequence[int]) -> torch.Tensor:
        out = torch.empty((len(toks), self._groups, self._group), dtype=torch.float16, device=self.device)
        groups: Dict[int, List[int]] = {}
        for i, t in enumerate(toks):
            if t in self._staged_kv:
                out[i] = self._staged_kv[t]
            elif t in self._pending:
                out[i] = self._pending[t]
            elif t in self._slot:
                groups.setdefault(_HBM, []).append(i)
            elif t in self._cold:
                groups.setdefault(self._cold[t][0], []).append(i)
            else:
                out[i] = self._prefill_kv[t]
        for tid, idx in groups.items():
            if tid == _HBM:
                src = torch.tensor([self._slot[toks[i]] for i in idx], device=self.device)
                rows = self._pool[src]
            else:
                rows = self._arenas[tid].get([self._cold[toks[i]][1] for i in idx], self.device)
            out[torch.tensor(idx, device=self.device)] = rows
        return out

    def _release(self, t: int) -> None:
        self._pending.pop(t, None)
        if t in self._slot:
            self._free.append(self._slot.pop(t))
        if t in self._cold:
            tid, row = self._cold.pop(t)
            self._arenas[tid].drop([row])

    def _apply_moves(self, moved: List[int], dest: List[int]) -> None:
        if self._pool is None or not moved:
            return
        self._wait_staging()
        by_dest: Dict[int, List[int]] = {}
        for t, d in zip(moved, dest):
            by_dest.setdefault(d, []).append(t)
        data = {d: self._read(ts) for d, ts in by_dest.items() if d != _EV}
        for t in moved:
            self._release(t)
        for d, rows in data.items():
            toks = by_dest[d]
            if d == _HBM:
                slots = [self._free.pop() for _ in toks]
                self._pool[torch.tensor(slots, device=self.device)] = rows
                self._slot.update(zip(toks, slots))
            else:
                for t, r in zip(toks, self._arenas[d].put(rows)):
                    self._cold[t] = (d, r)

    def _wait_staging(self) -> None:
        if self._stage_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._stage_event)
            self._stage_event = None

    def _stage(self, toks: List[int]) -> None:
        if self._pool is None or not toks:
            return
        groups: Dict[int, List[int]] = {}
        for t in toks:
            groups.setdefault(self._cold[t][0], []).append(t)
        ctx = torch.cuda.stream(self._stream) if self._stream is not None else nullcontext()
        with ctx:
            for tid, ts in groups.items():
                arena = self._arenas[tid]
                idx = torch.tensor([self._cold[t][1] for t in ts])
                q, s = arena.q[idx], arena.s[idx]
                if self._stream is not None:
                    q = q.pin_memory().to(self.device, non_blocking=True)
                    s = s.pin_memory().to(self.device, non_blocking=True)
                rows = unpack_kv(q, s, arena.bits, arena.group)
                self._staged_kv.update(zip(ts, rows.unbind(0)))
            if self._stream is not None:
                self._stage_event = torch.cuda.Event()
                self._stage_event.record(self._stream)

    def materialize_hbm(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(positions, keys, values)`` for HBM-resident tokens."""
        if self._pool is None:
            raise RuntimeError("no K/V supplied; controller is in accounting-only mode")
        toks = sorted(self._slot)
        rows = self._pool[torch.tensor([self._slot[t] for t in toks], dtype=torch.long, device=self.device)]
        g = self._groups // 2
        pos = torch.tensor(toks, dtype=torch.long, device=self.device)
        return pos, rows[:, :g].reshape(-1, *self._shape), rows[:, g:].reshape(-1, *self._shape)

    # -- control plane -----------------------------------------------------

    def _entropy(self, attn: torch.Tensor, step: int) -> torch.Tensor:
        if self.use_kernels and attn.dim() >= 2:
            return cuda_ext.attention_entropy_device(attn, step)
        p = attn.float().clamp_min(1e-12)
        p = p / p.sum(-1, keepdim=True)
        h = -(p * p.log()).sum(-1).mean()
        return (h / math.log(max(step, 2))).clamp(0.0, 1.0).reshape(1)

    def _aepd_step(self, e: torch.Tensor, step: int):
        # Adaptive thresholds are episode-specific; the Python detector owns them.
        if (not self.use_kernels) or self.cfg.aepd_adaptive:
            e_t = float(e)
            phase, fired = self.aepd.update(e_t, step)
            if fired:
                self.events.append(self.aepd.events[-1])
            return e_t, phase, fired, self.aepd.feature_vector()
        c = self.cfg
        cuda_ext.aepd_update_device(
            e, self._state, step, kappa=c.aepd_kappa, delta0=c.aepd_delta0, beta=c.aepd_beta,
            max_transitions=c.aepd_max_transitions, sigma2_var_window=c.ppm_var_window,
            refractory=c.aepd_refractory, fire_on_rise=c.aepd_fire_on_rise,
        )
        h = self._state[:16].cpu().numpy()  # single 64-byte readback per step
        phase, fired = GenerationPhase(int(h[8])), bool(h[10] > 0.5)
        if fired:
            self.events.append(PhaseEvent(step, self._phase, phase, c.aepd_kappa, float(h[0])))
        return float(h[13]), phase, fired, h[[0, 11, 4, 12]].astype(np.float32)

    def _history(self, n: int, step: int) -> torch.Tensor:
        if self.cfg.pcrp_rank_mass and self._last_mass is not None and int(self._last_mass.numel()) >= n:
            return self._last_mass[:n]
        if self.cfg.pcrp_use_ema:
            return self.ema_attn[:n]
        obs = max(step - self._origin, 1)
        return self.cum_attn[:n] / obs

    def _effective_mu(self, phase_idx: int, mass: torch.Tensor) -> float:
        mu = float(self.cfg.mu[_PHASES[phase_idx]])
        if not self.cfg.pcrp_adaptive_mu:
            return mu
        w = min(int(self.cfg.pcrp_recency_window), int(mass.numel()))
        rec = float(mass[-w:].sum()) if w else 0.0
        lo, hi = self.cfg.pcrp_recency_lo, self.cfg.pcrp_recency_hi
        blend = min(1.0, max(0.0, (rec - lo) / max(hi - lo, 1e-6)))
        return (1.0 - blend) * 1.0 + blend * mu

    def _structure(self, mass: torch.Tensor) -> Tuple[float, float]:
        a = mass.detach().float()
        total = float(a.sum())
        if total > 0:
            a = a / total
        n = int(a.numel())
        w = min(int(self.cfg.pcrp_recency_window), n)
        rec = float(a[-w:].sum()) if w else 0.0
        kstar = int(torch.sort(a, descending=True).values.cumsum(0).lt(self.cfg.pcrp_kstar_target).sum().item()) + 1
        kstar = max(1, min(kstar, n))
        return rec, kstar / float(max(n, 1))

    def _budget(self, phase_idx: int, mass: torch.Tensor) -> int:
        phase_k = self._budgets[phase_idx]
        if not self.cfg.pcrp_adaptive_budget:
            return phase_k
        a = mass.detach().float()
        total = float(a.sum())
        if total > 0:
            a = a / total
        n = int(a.numel())
        kstar = int(torch.sort(a, descending=True).values.cumsum(0).lt(self.cfg.pcrp_kstar_target).sum().item()) + 1
        kstar = max(1, min(kstar, max(n, 1)))
        beta = float(self.cfg.pcrp_kstar_ema)
        self._ks_ema = float(kstar) if self._ks_ema is None else beta * self._ks_ema + (1.0 - beta) * kstar
        self._update_margin(mass)
        scale = float(self.cfg.pcrp_kstar_scale) * self._margin
        need = int(math.ceil(scale * self._ks_ema))
        floor_frac = float(self.cfg.pcrp_budget_floor_frac)
        floor = 1 if floor_frac <= 0 else max(1, int(floor_frac * self.m_max))
        return min(self.m_max, max(floor, need))

    def _update_margin(self, mass: torch.Tensor) -> None:
        if not self.cfg.pcrp_margin_feedback or self.n <= 0:
            return
        prev = self.tier[: self.n] == _HBM
        if not bool(prev.any()):
            return
        covered = float(mass[: self.n][prev].sum())
        target = float(self.cfg.pcrp_kstar_target)
        if covered < target:
            self._margin = min(float(self.cfg.pcrp_margin_max), self._margin * target / max(covered, 1e-3))
        else:
            self._margin = max(1.0, self._margin * 0.995)

    def _scores(self, phase_idx: int, step: int, mu: Optional[float] = None) -> torch.Tensor:
        n = self.n
        hist = self._history(n, step)
        mu_v = float(self.cfg.mu[_PHASES[phase_idx]] if mu is None else mu)
        age = (step - self.last_hit[:n]).clamp_min(0).float()
        recency = torch.exp(-self.cfg.recency_gamma * age)
        alive = self.tier[:n] != _EV
        hist_mass = hist.masked_fill(~alive, 0).sum()
        rec_mass = recency.masked_fill(~alive, 0).sum().clamp_min(1e-8)
        # Raw recency is O(1) while attention mass is O(1/N). Match totals
        # so μ actually trades history against recency.
        recency_scale = hist_mass / rec_mass
        if self.use_kernels and not self.cfg.pcrp_rank_mass:
            ph = torch.tensor([float(phase_idx + 1)], device=self.device)
            mu_tab = self._mu.clone()
            mu_tab[phase_idx] = mu_v
            # obs_steps=1 makes the kernel treat hist as an already-normalized mass.
            return cuda_ext.pcrp_score(
                hist, self.last_hit[:n], self.tier[:n], self.is_sink[:n], ph,
                mu_tab, self.cfg.recency_gamma, self.cfg.sink_bonus, step, 1,
                float(recency_scale),
            )
        if self.cfg.pcrp_rank_mass:
            s = hist + self.cfg.sink_bonus * self.is_sink[:n].float()
            return s.masked_fill(~alive, -1e30)
        s = mu_v * hist + (1 - mu_v) * recency * recency_scale
        s = s + self.cfg.sink_bonus * self.is_sink[:n].float()
        return s.masked_fill(~alive, -1e30)

    def _reserve_recent(self, order: torch.Tensor, k: int) -> torch.Tensor:
        """Put a short recent tail ahead of the score order, without exceeding k."""
        reserve = int(self.cfg.pcrp_recent_reserve)
        if reserve <= 0 or k <= 0:
            return order
        n = int(order.numel())
        reserve = min(reserve, k, n)
        recent = torch.arange(n - reserve, n, device=order.device, dtype=order.dtype)
        recent_set = torch.zeros(n, dtype=torch.bool, device=order.device)
        recent_set[recent] = True
        rest = order[~recent_set[order]]
        return torch.cat([recent, rest])

    def _age_step(self, order: torch.Tensor, k: int, p: int, step: int) -> None:
        n, dwell = self.n, self.cfg.cpu_dwell()
        if self.use_kernels:
            cuda_ext.pcrp_age(
                order, torch.tensor([k], dtype=torch.int32, device=self.device),
                self.tier[:n], self.tier_enter[:n],
                torch.tensor([float(p + 1)], device=self.device), step, *self._tabs, dwell,
            )
            return
        cur, ent = self.tier[:n], self.tier_enter[:n]
        keep = torch.zeros(n, dtype=torch.bool, device=self.device)
        keep[order[:k]] = True
        keep &= cur != _EV
        drop = ~keep
        age = step - ent
        h2c, c2n, lim = self._h2c[p], self._c2n[p], self._age[p]
        cpu = drop & ((cur == _C8) | (cur == _C4))
        nvme = drop & ((cur == _N4) | (cur == _N2))
        new = cur.clone()
        to_hbm = keep & (cur != _HBM)
        to_cpu = drop & (cur == _HBM)
        to_nvme = cpu & (age >= dwell)
        new[to_hbm] = _HBM
        new[to_cpu] = h2c
        new[to_nvme] = c2n
        new[nvme & (age > lim)] = _EV
        if h2c == _C4:
            new[cpu & ~to_nvme] = _C4
        if c2n == _N2:
            new[nvme & (age <= lim)] = _N2
        ent[to_hbm | to_cpu | to_nvme] = step
        self.tier[:n] = new

    @torch.no_grad()
    def on_decode_step(
        self,
        step: int,
        attn_probs,
        *,
        new_key: Optional[torch.Tensor] = None,
        new_value: Optional[torch.Tensor] = None,
        entropy: Optional[float] = None,
        phase: Optional[GenerationPhase] = None,
    ) -> GpuStepTrace:
        """Run one step. ``attn_probs`` covers positions ``[0, step)``.

        ``entropy`` overrides E_t (e.g. a kernel-side reduction) and
        ``phase`` overrides AEPD (oracle-phase experiments).
        """
        attn = torch.as_tensor(attn_probs, device=self.device)
        mass = attn.reshape(-1, attn.shape[-1]).float().mean(0).contiguous()
        length = mass.shape[0]
        added = list(range(self.n, length))
        if length > self._cap:
            self._alloc(max(length, 2 * self._cap))
        if added:
            self.tier[self.n : length] = _HBM
            self.last_hit[self.n : length] = step
            self.tier_enter[self.n : length] = step
            self.n = length
            if self._pool is not None:
                if new_key is None or new_value is None or len(added) != 1:
                    raise ValueError("new_key/new_value required for each new token")
                self._pending[added[0]] = self._rows(new_key[None], new_value[None])[0]

        e = self._entropy(attn, step) if entropy is None else torch.tensor([float(entropy)], device=self.device)
        e_t, det, fired, feat = self._aepd_step(e, step)
        if phase is not None:
            det, fired = GenerationPhase(phase), phase != self._phase
        self._phase = det
        n = self.n

        if self.use_kernels:
            cuda_ext.pcrp_observe(mass, self.cum_attn[:n], self.last_hit[:n], step)
        else:
            self.cum_attn[:n] += mass
            self.last_hit[:n].masked_fill_(mass > 1.0 / n, step)
        lam = float(self.cfg.attn_ema_lambda)
        self.ema_attn[:n] = lam * self.ema_attn[:n] + (1.0 - lam) * mass
        self._last_mass = mass

        if phase is None and self.cfg.aepd_structure:
            rec, support = self._structure(mass)
            det, fired_s = self.aepd.observe_structure(rec, support, step)
            if fired_s:
                fired = True
                self.events.append(self.aepd.events[-1])
            self._phase = det
        if fired:
            # A new regime should not inherit the previous support margin.
            self._ks_ema = None
            self._margin = 1.0
        p = int(self._phase) - 1

        before = self.tier[:n].clone()
        mu = self._effective_mu(p, mass)
        k = self._budget(p, mass)
        order = torch.argsort(self._scores(p, step, mu), descending=True, stable=True)
        order = self._reserve_recent(order, k)
        self._age_step(order, k, p, step)
        after = self.tier[:n]

        # One readback covers counts and moves.
        snap = torch.stack([before, after]).cpu().numpy()
        b, a = snap[0], snap[1]
        moved = np.nonzero(b != a)[0]
        promoted_idx = moved[a[moved] == _HBM]
        promoted = set(promoted_idx.tolist())

        hits = promoted & self._staged
        stall = sum(self._miss[int(b[t])] for t in promoted - hits)

        if self._pool is not None:
            if self._prefill_kv is not None:
                idx = np.arange(n)
            else:
                idx = np.union1d(moved, np.array(added, dtype=np.int64)).astype(np.int64)
            self._apply_moves(idx.tolist(), a[idx].tolist())
            self._prefill_kv = None
        if fired:
            # Reloads often trail the boundary, so keep staged rows for W steps.
            self._hold_until = step + self.cfg.ppm_horizon
        if self._staged:
            self._staged = {t for t in self._staged if a[t] == b[t]}
            self._staged_kv = {t: r for t, r in self._staged_kv.items() if t in self._staged}

        self.predictor.push(feat, step)
        order_pf = None
        if fired:
            self.predictor.on_phase_fire(step, det)
        elif step <= self._hold_until:
            pass
        elif self.cfg.ppm_enabled and p < min(self.cfg.aepd_max_transitions, 2):
            order_pf = self._maybe_prefetch(step, p, a)
        else:
            self._drop_staging()

        pf = order_pf.bytes_estimate if order_pf else 0.0
        src, dst = b[moved], a[moved]
        size = self.bpt * np.asarray(_SCALE)
        on_nvme = np.array([False, False, True, True, False, False])
        up, down = dst == _HBM, src == _HBM
        pcie = size[src[up]].sum() + size[dst[down]].sum() + pf
        nvme = size[src[up & on_nvme[src]]].sum() + size[dst[on_nvme[dst] & ~on_nvme[src]]].sum()

        counts = np.bincount(a, minlength=6).tolist()
        trace = GpuStepTrace(
            step=step, phase=det, entropy=e_t, phase_fired=fired, budget=k,
            hbm_tokens=counts[_HBM], prefetch=order_pf,
            footprint={ID_TIER[i].value: counts[i] * self.bpt * _SCALE[i] for i in range(6)},
            tier_counts={ID_TIER[i].value: counts[i] for i in range(6)},
            promoted=len(promoted), prefetch_hits=len(hits), stall_ms=stall,
            prefetch_bytes=pf, pcie_bytes=float(pcie), nvme_bytes=float(nvme),
        )
        if self.keep_traces:
            self.traces.append(trace)
        return trace

    def _drop_staging(self) -> None:
        if self._staged or self._staged_kv:
            self._wait_staging()
            self._staged, self._staged_kv = set(), {}

    def _maybe_prefetch(self, step: int, p: int, tiers: np.ndarray) -> Optional[PrefetchOrder]:
        prob = self.predictor.probability()
        if prob < self.cfg.ppm_transition_threshold:
            if prob < 0.25:
                self._drop_staging()
            return None
        nxt = p + 1
        # F_t = top-K cold tokens under the next phase's score at t+W.
        scores = self._scores(nxt, step + self.cfg.ppm_horizon)
        cur = self.tier[: self.n]
        scores = scores.masked_fill((cur == _HBM) | (cur == _EV), -1e30)
        k = min(self.cfg.ppm_prefetch_k, self._budgets[nxt], self.n)
        top = torch.topk(scores, k).indices.cpu().numpy()
        cand = [int(t) for t in top if tiers[t] not in (_HBM, _EV)]
        if not cand:
            return None
        cap, moved, new = self.cfg.prefetch_cap_bytes(), 0.0, []
        for t in cand:
            if t in self._staged:
                continue
            if len(self._staged) + len(new) >= k:
                break
            cost = self.bpt * _SCALE[tiers[t]]
            if moved > 0 and moved + cost > cap:
                break
            moved += cost
            new.append(t)
        self._staged.update(new)
        self._stage(new)
        return PrefetchOrder(
            step=step, predicted_phase=_PHASES[nxt], token_ids=new, probability=prob,
            bytes_estimate=moved, predictor=PredictorKind(self.cfg.ppm_predictor).value,
        )

    # -- queries -----------------------------------------------------------

    @property
    def phase(self) -> GenerationPhase:
        return self._phase

    def retained_positions(self) -> List[int]:
        return (self.tier[: self.n] == _HBM).nonzero().flatten().tolist()

    def attention_mask_over_prefix(self, seq_len: int) -> torch.Tensor:
        mask = torch.zeros(seq_len, dtype=torch.bool, device=self.device)
        m = min(seq_len, self.n)
        mask[:m] = self.tier[:m] == _HBM
        return mask

    def summary(self) -> Dict[str, float]:
        if not self.traces:
            return {}
        hbm = [t.footprint[QuantTier.HBM_FP16.value] for t in self.traces]
        return {
            "steps": float(len(self.traces)),
            "m_max": float(self.m_max),
            "transitions": float(sum(t.phase_fired for t in self.traces)),
            "peak_hbm_bytes": max(hbm),
            "mean_hbm_bytes": float(np.mean(hbm)),
            "promoted": float(sum(t.promoted for t in self.traces)),
            "prefetch_hits": float(sum(t.prefetch_hits for t in self.traces)),
            "stall_ms": float(sum(t.stall_ms for t in self.traces)),
            "prefetch_bytes": float(sum(t.prefetch_bytes for t in self.traces)),
            "pcie_bytes": float(sum(t.pcie_bytes for t in self.traces)),
            "nvme_bytes": float(sum(t.nvme_bytes for t in self.traces)),
        }
