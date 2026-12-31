# Figures by hardware

`results/figures` is split by the machine that produced the underlying run.

- `mps/`: Mac Apple MPS run with Qwen2.5-0.5B.
- `rtx4060/`: RTX 4060 Laptop GPU run with SmolLM2-135M-Instruct.

Each hardware folder contains:

- `real/`: mechanism figures from recorded attention traces.
- `synthetic/`: functional figures from synthetic traces. These are not real-data accuracy results.
- `suite/`: the numbered experiment plots from that hardware run.

The same MPS figures are also copied under `results/mps/figures/`. The RTX figures are also under `results/rtx4060_2026-12-31/figures/`.
