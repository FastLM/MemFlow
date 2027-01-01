# Measured supplementary results

All measurements below use real model predictions and official benchmark
scorers. They are supplementary experiments, not the requested FP16
LLaMA-3-8B MemFlow main-model results. Each linked directory contains a
`score.json` with task counts and checksums, a `manifest.json`, and a
`RESULT_SCOPE.txt` that states the configuration and limitations. Raw
predictions containing Chinese output remain local to keep every uploaded
file and filename in English.

| Model | Benchmark | Context | Generation limit | Predictions | Reported score |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B FP16 | [LongBench](qwen05b_longbench_8k_50/score.json) | 8K | 128 | 16 x 50 | 19.65% macro |
| Qwen2.5-0.5B FP16 | [LongBench](qwen05b_longbench_32k_50/score.json) | 32K | 128 | 16 x 50 | 19.56% macro |
| Qwen2.5-0.5B FP16 | [LongBench](qwen05b_longbench_8k_g512_50/score.json) | 8K | 512 | 16 x 50 | 19.83% macro |
| Qwen2.5-0.5B FP16 | [LongBench](qwen05b_longbench_8k_g1024_50/score.json) | 8K | 1,024 | 16 x 50 | 20.30% macro |
| Qwen2.5-0.5B FP16, beam 4 | [LongBench](qwen05b_longbench_8k_beam4_50/score.json) | 8K | 128 | 16 x 50 | 18.12% macro |
| Qwen2.5-0.5B FP16 | [RULER single configuration](qwen05b_ruler_32k_50/score.json) | 32K | 128 | 50 | 100.00% accuracy |
| Qwen2.5-0.5B FP16 | [RULER eight retrieval configurations](qwen05b_ruler_32k_full/score.json) | 32K | 128 | 8 x 50 | 62.62% macro accuracy |
| Qwen2.5-0.5B FP16 | [SCROLLS](qwen05b_scrolls_8k_50/score.json) | 8K | 128 | 3 x 50 | 7.2252%, 2.2034%, 1.3727% |
| LLaMA-3-8B-Instruct Q4_K_M | [LongBench](llama3_8b_instruct_q4_longbench_8k_50/score.json) | 8K | 128 | 16 x 50 | 40.34% macro |
| LLaMA-3-8B-Instruct Q4_K_M | [SCROLLS](llama3_8b_instruct_q4_scrolls_8k_50/score.json) | 8K | 128 | 3 x 50 | 15.7970%, 11.1516%, 12.7615% |
| LLaMA-3-8B-Instruct Q4_K_M | [LongBench protocol v2](llama3_8b_instruct_q4_longbench_8k_50_v2/score.json) | 8K | official per task | 16 x 50 | 39.45% macro |
| LLaMA-3-8B-Instruct Q4_K_M | [SCROLLS protocol v2](llama3_8b_instruct_q4_scrolls_8k_50_v2/score.json) | 8K | 512 | 3 x 50 | 23.3044%, 14.3956%, 13.1430% |
| LLaMA-3-8B-Instruct Q4_K_M | [RULER retrieval protocol v2](llama3_8b_instruct_q4_ruler_8k_50_v2/score.json) | 8K | 128 / 256 | 8 x 50 | 96.75% macro accuracy |
| Qwen2.5-7B-Instruct Q4_K_M | [LongBench protocol v2](qwen25_7b_instruct_q4_longbench_8k_50_v2/score.json) | 8K | official per task | 16 x 50 | 43.44% macro |
| Qwen2.5-7B-Instruct Q4_K_M | [SCROLLS protocol v2](qwen25_7b_instruct_q4_scrolls_8k_50_v2/score.json) | 8K | 512 | 3 x 50 | 24.2577%, 15.3216%, 16.8684% |
| Qwen2.5-7B-Instruct Q4_K_M | [RULER retrieval protocol v2](qwen25_7b_instruct_q4_ruler_8k_50_v2/score.json) | 8K | 128 / 256 | 8 x 50 | 98.62% macro accuracy |

SCROLLS scores are official ROUGE geometric means, ordered GovReport,
SummScreenFD, and QMSum. The Qwen LongBench 8K generation-length sweep
uses the same selection policy; G=512 and G=1024 differ from G=128 by
+0.18 and +0.65 percentage points, respectively. The Qwen 32K G=128 run
differs from its 8K counterpart by -0.09 percentage points. The Qwen
beam-four supplementary run differs from matched greedy decoding by -1.53
percentage points; it does not measure MemFlow beam memory behavior. The Qwen
Transformers runtime emitted a sliding-window attention warning despite
`use_sliding_window=false` in its model config; see the scope notes.

The protocol-v2 LongBench row uses model-aware chat templates, official
per-task generation limits, and task-specific prediction normalization.
Its 39.45% macro result is below the proposed 44-47% range; GovReport is
29.40% and PassageCount is 0.00%. Earlier rows use the previous protocol
and are not directly comparable. See the v2 scope note for limits.

The protocol-v2 LLaMA LongBench macro is 0.89 points below its earlier
40.34% result, even though GovReport rises by 5.31 points. Official
`dataset2maxlen` caps both code tasks at 64 generated tokens, compared
with 128 in the earlier run; their measured scores are lower by 9.34
points (LCC) and 9.00 points (RepoBench-P). The 8K context and Q4_K_M
quantization also limit interpretation. The proposed 44-47% LLaMA macro
target was not met, so these 50-example results do not justify a full
LongBench run yet.

See [UNRUN_EXPERIMENTS.txt](UNRUN_EXPERIMENTS.txt) for the main experiments
that still require more GPU memory, a validated long-context model, or an
integrated model-serving implementation.
