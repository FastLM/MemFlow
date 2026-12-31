# MemFlow local results on Apple MPS (2026-12-30)

## Hardware

These files were produced on a Mac with Apple Silicon, 16 CPU cores, and 128 GB of unified memory. There is no NVIDIA GPU and no CUDA device.

- Model inference, trace recording, and closed-loop decoding used Apple MPS.
- The bandwidth sweep in task 2 and in `figures/` used the CPU, because that sweep had no CUDA device.
- Tables labeled `modeled` are analytical estimates, not MPS measurements.

MPS is the Mac GPU backend. It is not the same as running the model on the CPU.

## Contents

- `experiments/qwen05b_small/`: the 25-task small-scale suite on Qwen2.5-0.5B. Cross-model and throughput tasks also used GPT-2 and DistilGPT-2.
- `traces/`: earlier Qwen2.5-0.5B attention traces from LongBench `gov_report`, `qasper`, `hotpotqa`, and `lcc`.
- `figures/real/`: mechanism figures replayed from those recorded traces.
- `figures/synthetic/`: functional figures from synthetic traces. These are not real-data accuracy results.
- `figures/suite/`: the numbered experiment plots from the MPS run.

The shared figure tree keeps this hardware under `results/figures/mps/`.

See `experiments/qwen05b_small/INDEX.md` and each task `run.log`.

The RTX 4060 results remain in `results/rtx4060_2026-12-31/`. Formal RULER and LongBench score files remain in `results/formal_eval/`.
