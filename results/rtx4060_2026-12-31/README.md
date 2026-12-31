# MemFlow results on an RTX 4060 laptop GPU (2026-12-31)

## Completed experiments

The main run completed 24 of the 25 tasks in the repository's `small` configuration. Task 17, which requires a second model, was completed in the separate `crossmodel_4060` run. Together, the two runs cover all 25 tasks. Each task directory contains its result, tables or figures where applicable, and its log.

The main model was SmolLM2-135M-Instruct. The cross-model task also used Qwen2.5-0.5B. The data came from the public LongBench dataset. The device was an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB of VRAM. See the main run's `config.json` and `task_00_env_check/result.json` for parameters and software versions.

## Evidence and limits

- `experiments/synthetic_4060/` and `figures/synthetic/` use synthetic traces for functional checks. They are not real-data accuracy results.
- `energy.json` uses preset inputs. Results labeled `modeled` are analytical estimates, not measurements on the RTX 4060.
- The default CUDA bandwidth sweep ran out of GPU memory. `bw_sweep_cuda_bounded.json` contains six measured points at shorter sequence lengths and smaller batches.
- The `full` configuration and the `beam=4` subcase of task 24 were not run. See `limitations.txt`.

## Review entry points

- Main run: `experiments/smollm2_135m_4060_small/INDEX.md`
- Cross-model task: `experiments/crossmodel_4060/task_17_cross_model/result.json`
- Unrun settings and reasons: `limitations.txt`
- Mechanism figures from the recorded SmolLM2 traces: `figures/real/`
- The shared figure tree keeps this hardware under `results/figures/rtx4060/`.
