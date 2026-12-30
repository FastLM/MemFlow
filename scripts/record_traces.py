#!/usr/bin/env python3
"""Record per-step attention traces from a HuggingFace causal LM.

Each ``.npz`` holds, for greedy decoding with a full KV cache:
  entropy   [G]       E_t = mean over (layer, head) of H / log t
  attn      [G, T]    attention mass averaged over layers and heads
  prefill   [P]       mean attention of the last prefill queries
  meta      JSON      model, source, lengths, geometry

Example::

    python scripts/record_traces.py --model Qwen/Qwen2.5-0.5B \\
        --data data/*.jsonl --out results/traces
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def _text(rec: dict) -> str:
    for key in ("context", "text", "input", "prompt"):
        if rec.get(key):
            return rec[key]
    raise KeyError("record has no context/text/input/prompt field")


@torch.no_grad()
def record(model, ids: torch.Tensor, gen_len: int):
    P = ids.shape[1]
    out = model(ids, use_cache=True, output_attentions=True)
    prefill = torch.stack([a[0, :, -32:].float().mean((0, 1)) for a in out.attentions]).mean(0)
    past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    attn = np.zeros((gen_len, P + gen_len), dtype=np.float16)
    ent = np.zeros(gen_len, dtype=np.float32)
    for i in range(gen_len):
        out = model(nxt, past_key_values=past, use_cache=True, output_attentions=True)
        past = out.past_key_values
        a = torch.cat([x[0, :, -1].float() for x in out.attentions])  # [L*H, t]
        t = a.shape[-1]
        p = a.clamp_min(1e-12)
        ent[i] = float(-(p * p.log()).sum(-1).mean()) / math.log(t)
        attn[i, :t] = a.mean(0).cpu().numpy()
        nxt = out.logits[:, -1:].argmax(-1)
    return ent, attn, prefill.cpu().numpy().astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", nargs="+", required=True, help="JSONL files")
    ap.add_argument("--out", default="results/traces")
    ap.add_argument("--per-file", type=int, default=4)
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--gen-len", type=int, default=300)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="eager")
    model.to(args.device).eval()
    c = model.config
    heads = c.num_attention_heads
    geom = dict(
        num_layers=c.num_hidden_layers,
        num_kv_heads=getattr(c, "num_key_value_heads", None) or heads,
        head_dim=getattr(c, "head_dim", None) or c.hidden_size // heads,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in args.data:
        done = 0
        with open(f) as fh:
            for line in fh:
                if done >= args.per_file:
                    break
                ids = tok(_text(json.loads(line))[: 8 * args.prompt_len], return_tensors="pt").input_ids
                if ids.shape[1] < args.prompt_len:
                    continue
                ent, attn, pre = record(model, ids[:, : args.prompt_len].to(args.device), args.gen_len)
                meta = dict(model=Path(args.model).name, source=Path(f).stem, prompt_len=args.prompt_len,
                            gen_len=args.gen_len, kind="recorded", **geom)
                np.savez_compressed(out / f"{meta['source']}_{done:03d}.npz", entropy=ent, attn=attn,
                                    prefill=pre, meta=json.dumps(meta))
                done += 1
                print(f"{meta['source']} #{done}: mean E={ent.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
