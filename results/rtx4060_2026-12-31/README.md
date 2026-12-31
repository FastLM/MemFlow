# MemFlow 本机实验结果（RTX 4060，2026-12-31）

## 完成情况

`experiments/smollm2_135m_4060_small/index.json` 中 24 项为 `done`。第 17 项需要第二个模型，结果在 `experiments/crossmodel_4060/task_17_cross_model/`，状态为 `done`。因此 25 项任务在 `small` 配置下均已完成。每项的 `result.json`、CSV、图和日志保留在对应目录。

主模型：SmolLM2-135M-Instruct。跨模型任务额外使用 Qwen2.5-0.5B。数据：公开 LongBench。设备：NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存。运行参数与软件版本见主运行的 `config.json` 和 `task_00_env_check/result.json`。

## 证据边界

- `experiments/synthetic_4060/` 与 `figures/synthetic/` 是合成轨迹，用于功能检查，不代表真实数据准确率。
- `energy.json` 使用脚本预设参数。实验目录中标记为 `modeled` 的数据是解析模型结果，不是 4060 实测。
- 默认 CUDA 带宽扫描在 8 GB 显存上 OOM。`bw_sweep_cuda_bounded.json` 是缩小序列长度与 batch 后的 6 点实测。
- `full` 规模未运行；task 24 的 `beam=4` 子项也未运行。详见 `无法运行的实验及原因.txt`。

## 核对入口

- 主运行：`experiments/smollm2_135m_4060_small/INDEX.md`
- 跨模型：`experiments/crossmodel_4060/task_17_cross_model/result.json`
- 未运行范围与原因：`无法运行的实验及原因.txt`
