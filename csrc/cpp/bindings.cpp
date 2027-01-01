// pybind11 bindings for MemFlow C++/CUDA extension.

#include "memflow/aepd.h"
#include "memflow/block_manager.h"
#include "memflow/entropy.h"

#ifdef MEMFLOW_WITH_CUDA
#include "memflow/cusum_gpu.h"
#include "memflow/kv_ops.h"
#include "memflow/pcrp_gpu.h"
#include "memflow/prefetch.h"
#include "memflow/quantize.h"
#endif

#include <torch/extension.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "MemFlow C++/CUDA kernels + controllers (AEPD / PCRP / PPM I/O)";
  m.attr("with_cuda") = py::bool_(
#ifdef MEMFLOW_WITH_CUDA
      true
#else
      false
#endif
  );

  // ---- Entropy ----
  m.def("attention_entropy",
        [](const torch::Tensor& attn, int64_t step) {
#ifdef MEMFLOW_WITH_CUDA
          if (attn.is_cuda()) return memflow::attention_entropy_cuda(attn, step);
#endif
          return memflow::attention_entropy_cpu(attn, step);
        },
        py::arg("attn_probs"), py::arg("step"),
        "Macro entropy E_t = H_bar / log(t)");

  m.def("attention_entropy_with_heads",
        [](const torch::Tensor& attn, int64_t step) {
          torch::Tensor heads;
          float e = memflow::attention_entropy_with_heads_cuda(attn, step, heads);
          return py::make_tuple(e, heads);
        },
        py::arg("attn_probs"), py::arg("step"));

  m.def("attention_entropy_from_logits",
        &memflow::attention_entropy_from_logits_cuda,
        py::arg("logits"), py::arg("step"));

  m.def("attention_entropy_cpu", &memflow::attention_entropy_cpu,
        py::arg("attn_probs"), py::arg("step"));

#ifdef MEMFLOW_WITH_CUDA
  m.def(
      "quantize_kv",
      [](const torch::Tensor& key, const torch::Tensor& value, int bits) {
        auto q = memflow::quantize_kv_cuda(key, value, bits);
        return py::make_tuple(q.q_key, q.q_value, q.scale_k, q.scale_v, q.bits);
      },
      py::arg("key"), py::arg("value"), py::arg("bits") = 8);

  m.def("dequantize_kv", &memflow::dequantize_kv_cuda,
        py::arg("q_key"), py::arg("q_value"), py::arg("scale_k"),
        py::arg("scale_v"), py::arg("bits") = 8);

  m.def("gather_kv_rows", &memflow::gather_kv_rows_cuda,
        py::arg("src"), py::arg("indices"));

  // ---- GPU control plane (device-side AEPD + PCRP) ----
  m.def("attention_entropy_device", &memflow::attention_entropy_device_cuda,
        py::arg("attn_probs"), py::arg("step"),
        "E_t as a CUDA float32[1] tensor (no host sync)");

  m.def("aepd_state_new",
        [](int64_t window) {
          return memflow::aepd_state_new_cuda(
              window, torch::Device(torch::kCUDA));
        },
        py::arg("window") = 512,
        "Allocate zero-initialized device AEPD state (header + ring)");

  m.def("aepd_update_device", &memflow::aepd_update_cuda,
        py::arg("e_t"), py::arg("state"), py::arg("step"),
        py::arg("kappa") = 0.15, py::arg("delta0") = 0.02,
        py::arg("beta") = 0.9, py::arg("max_transitions") = 2,
        py::arg("sigma2_var_window") = 128, py::arg("refractory") = 10,
        py::arg("fire_on_rise") = false,
        "In-place device CUSUM update from a device entropy scalar");

  m.def("pcrp_observe", &memflow::pcrp_observe_cuda,
        py::arg("mass"), py::arg("cum_attn"), py::arg("last_hit"),
        py::arg("step"),
        "Accumulate attention mass into device token state");

  m.def("pcrp_score", &memflow::pcrp_score_cuda,
        py::arg("cum_attn"), py::arg("last_hit"), py::arg("tier"),
        py::arg("is_sink"), py::arg("phase_dev"), py::arg("mu_tab"),
        py::arg("recency_gamma"), py::arg("sink_bonus"), py::arg("step"),
        py::arg("obs_steps") = 0,
        py::arg("recency_scale") = 1.0,
        "Phase-conditioned scores on device (phase read from device)");

  m.def("pcrp_age", &memflow::pcrp_age_cuda,
        py::arg("order"), py::arg("k_max_dev"), py::arg("tier"),
        py::arg("tier_enter"), py::arg("phase_dev"), py::arg("step"),
        py::arg("hbm_to_cpu_tab"), py::arg("cpu_to_nvme_tab"),
        py::arg("age_limit_tab"), py::arg("cpu_dwell") = 20,
        "Device aging: promote top-k_max, demote/age the rest per phase");
#endif

  // ---- AEPD controller ----
  py::enum_<memflow::Phase>(m, "Phase")
      .value("CONTEXT_SCAN", memflow::Phase::kContextScan)
      .value("REASONING", memflow::Phase::kReasoning)
      .value("SYNTHESIS", memflow::Phase::kSynthesis);

  py::enum_<memflow::QuantTier>(m, "QuantTier")
      .value("HBM_FP16", memflow::QuantTier::kHbmFp16)
      .value("CPU_INT8", memflow::QuantTier::kCpuInt8)
      .value("NVME_INT4", memflow::QuantTier::kNvmeInt4)
      .value("NVME_INT2", memflow::QuantTier::kNvmeInt2)
      .value("EVICTED", memflow::QuantTier::kEvicted)
      .value("CPU_INT4", memflow::QuantTier::kCpuInt4);

  py::class_<memflow::AepdParams>(m, "AepdParams")
      .def(py::init<>())
      .def_readwrite("kappa", &memflow::AepdParams::kappa)
      .def_readwrite("delta0", &memflow::AepdParams::delta0)
      .def_readwrite("beta", &memflow::AepdParams::beta)
      .def_readwrite("trailing_mean_window",
                     &memflow::AepdParams::trailing_mean_window)
      .def_readwrite("max_transitions", &memflow::AepdParams::max_transitions)
      .def_readwrite("refractory", &memflow::AepdParams::refractory)
      .def_readwrite("fire_on_rise", &memflow::AepdParams::fire_on_rise);

  py::class_<memflow::AepdFeature>(m, "AepdFeature")
      .def_readonly("ema", &memflow::AepdFeature::ema)
      .def_readonly("delta", &memflow::AepdFeature::delta)
      .def_readonly("g", &memflow::AepdFeature::g)
      .def_readonly("sigma2", &memflow::AepdFeature::sigma2);

  py::class_<memflow::PhaseEvent>(m, "PhaseEvent")
      .def_readonly("step", &memflow::PhaseEvent::step)
      .def_readonly("from_phase", &memflow::PhaseEvent::from)
      .def_readonly("to_phase", &memflow::PhaseEvent::to)
      .def_readonly("cusum", &memflow::PhaseEvent::cusum)
      .def_readonly("entropy", &memflow::PhaseEvent::entropy);

  py::class_<memflow::AepdController>(m, "AepdController")
      .def(py::init<memflow::AepdParams>(),
           py::arg("params") = memflow::AepdParams{})
      .def("reset", &memflow::AepdController::reset)
      .def("update", &memflow::AepdController::update, py::arg("e_t"),
           py::arg("step"))
      .def("phase", &memflow::AepdController::phase)
      .def("transitions", &memflow::AepdController::transitions)
      .def("ema", &memflow::AepdController::ema)
      .def("g", &memflow::AepdController::g)
      .def("feature", &memflow::AepdController::feature)
      .def("events", &memflow::AepdController::events);

  // ---- Block manager / PCRP ----
  py::class_<memflow::PcrpParams>(m, "PcrpParams")
      .def(py::init<>())
      .def_readwrite("mu_i", &memflow::PcrpParams::mu_i)
      .def_readwrite("mu_ii", &memflow::PcrpParams::mu_ii)
      .def_readwrite("mu_iii", &memflow::PcrpParams::mu_iii)
      .def_readwrite("recency_gamma", &memflow::PcrpParams::recency_gamma)
      .def_readwrite("sink_bonus", &memflow::PcrpParams::sink_bonus)
      .def_readwrite("attn_ema_lambda", &memflow::PcrpParams::attn_ema_lambda)
      .def_readwrite("num_sink_tokens", &memflow::PcrpParams::num_sink_tokens)
      .def_readwrite("budget_frac_i", &memflow::PcrpParams::budget_frac_i)
      .def_readwrite("budget_frac_ii", &memflow::PcrpParams::budget_frac_ii)
      .def_readwrite("budget_frac_iii", &memflow::PcrpParams::budget_frac_iii)
      .def_readwrite("m_max_tokens", &memflow::PcrpParams::m_max_tokens)
      .def_readwrite("prefetch_horizon_w",
                     &memflow::PcrpParams::prefetch_horizon_w);

  py::class_<memflow::EvictionResult>(m, "EvictionResult")
      .def_readonly("kept_hbm", &memflow::EvictionResult::kept_hbm)
      .def_readonly("evicted", &memflow::EvictionResult::evicted)
      .def_readonly("budget", &memflow::EvictionResult::budget)
      .def_property_readonly("demoted", [](const memflow::EvictionResult& r) {
        std::vector<std::pair<int32_t, int32_t>> out;
        out.reserve(r.demoted.size());
        for (auto& p : r.demoted)
          out.emplace_back(p.first, static_cast<int32_t>(p.second));
        return out;
      });

  py::class_<memflow::PhaseAwareBlockManager>(m, "PhaseAwareBlockManager")
      .def(py::init<int, int, memflow::PcrpParams>(),
           py::arg("block_size") = 16, py::arg("num_gpu_blocks") = 1024,
           py::arg("params") = memflow::PcrpParams{})
      .def("reset", &memflow::PhaseAwareBlockManager::reset)
      .def("register_tokens", &memflow::PhaseAwareBlockManager::register_tokens)
      .def(
          "observe_attention",
          [](memflow::PhaseAwareBlockManager& self, torch::Tensor mass,
             int64_t step) {
            auto m = mass.contiguous().to(torch::kFloat32).cpu();
            self.observe_attention(m.data_ptr<float>(),
                                   static_cast<int32_t>(m.numel()), step);
          },
          py::arg("mass"), py::arg("step"))
      .def("evict", &memflow::PhaseAwareBlockManager::evict, py::arg("phase"),
           py::arg("step"), py::arg("seq_len"))
      .def("allocate", &memflow::PhaseAwareBlockManager::allocate)
      .def("hbm_tokens", &memflow::PhaseAwareBlockManager::hbm_tokens)
      .def("cold_tokens", &memflow::PhaseAwareBlockManager::cold_tokens)
      .def("score", &memflow::PhaseAwareBlockManager::score)
      .def("budget_tokens", &memflow::PhaseAwareBlockManager::budget_tokens);

#ifdef MEMFLOW_WITH_CUDA
  py::class_<memflow::PrefetchRequest>(m, "PrefetchRequest")
      .def_readonly("step", &memflow::PrefetchRequest::step)
      .def_readonly("predicted_phase",
                     &memflow::PrefetchRequest::predicted_phase)
      .def_readonly("token_ids", &memflow::PrefetchRequest::token_ids)
      .def_readonly("probability", &memflow::PrefetchRequest::probability)
      .def_readonly("bytes", &memflow::PrefetchRequest::bytes);

  py::class_<memflow::AsyncPrefetchManager>(m, "AsyncPrefetchManager")
      .def(py::init<int, float, size_t>(), py::arg("queue_depth") = 8,
           py::arg("pcie_cap_frac") = 0.30f,
           py::arg("chunk_bytes") = 2 * 1024 * 1024)
      .def(
          "enqueue",
          [](memflow::AsyncPrefetchManager& self, int64_t step,
             memflow::Phase phase, float prob,
             const std::vector<int32_t>& token_ids,
             const std::vector<int64_t>& host_ptrs,
             const std::vector<int64_t>& device_ptrs, size_t bytes_per_token) {
            std::vector<void*> hp, dp;
            for (auto p : host_ptrs) hp.push_back(reinterpret_cast<void*>(p));
            for (auto p : device_ptrs) dp.push_back(reinterpret_cast<void*>(p));
            return self.enqueue(step, phase, prob, token_ids, hp, dp,
                                bytes_per_token);
          },
          py::arg("step"), py::arg("predicted_phase"), py::arg("probability"),
          py::arg("token_ids"), py::arg("host_ptrs"), py::arg("device_ptrs"),
          py::arg("bytes_per_token"))
      .def("poll", &memflow::AsyncPrefetchManager::poll)
      .def("sync", &memflow::AsyncPrefetchManager::sync)
      .def("release_staging", &memflow::AsyncPrefetchManager::release_staging)
      .def("staging_tokens", &memflow::AsyncPrefetchManager::staging_tokens)
      .def("busy", &memflow::AsyncPrefetchManager::busy);
#endif
}
