"""Run official RULER retrieval generators without shell quoting losses.

The upstream prepare.py builds a shell command containing multiline prompt
templates. On Windows this can silently cut prompts short, so this wrapper
passes the same arguments as a subprocess list and verifies every output.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import yaml

from experiments.formal_protocol import infer_ruler_template
from experiments.score_formal_ruler import RETRIEVAL_TASKS, read_rows


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-repo", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--template", default="auto",
                        help="auto selects an available official template from the tokenizer path")
    parser.add_argument("--tasks", nargs="+", choices=RETRIEVAL_TASKS,
                        default=list(RETRIEVAL_TASKS))
    args = parser.parse_args()
    if args.context_window <= 0 or args.num_samples <= 0:
        parser.error("context window and sample count must be positive")
    repo = args.official_repo.resolve()
    tokenizer_path = args.tokenizer_path.resolve()
    out_dir = args.out_dir.resolve()
    config_path = repo / "scripts/synthetic.yaml"
    constants_path = repo / "scripts/data/synthetic/constants.py"
    templates_path = repo / "scripts/data/template.py"
    essay_path = repo / "scripts/data/synthetic/json/PaulGrahamEssays.json"
    configs = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    constants = load_module("ruler_data_constants", constants_path).TASKS
    templates = load_module("ruler_templates", templates_path).Templates
    if args.template == "auto":
        args.template = infer_ruler_template(args.tokenizer_path)
    if args.template == "qwen":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        templates["qwen"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": "{task_template}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if args.template not in templates:
        parser.error(f"unknown model template: {args.template}")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "official_ruler_generated_data",
        "official_commit": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "official_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "essay_source_sha256": (hashlib.sha256(essay_path.read_bytes()).hexdigest()
                                if essay_path.exists() else None),
        "tokenizer_path": str(args.tokenizer_path),
        "tokenizer_config_sha256": hashlib.sha256(
            (tokenizer_path / "tokenizer_config.json").read_bytes()
        ).hexdigest(),
        "context_window_tokens": args.context_window,
        "num_samples_per_task": args.num_samples,
        "seed": args.seed,
        "model_template_type": args.template,
        **({"model_template_sha256": hashlib.sha256(
            templates[args.template].encode("utf-8")
        ).hexdigest()} if args.template == "qwen" else {}),
        "tasks": args.tasks,
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{out_dir} belongs to a different RULER data run")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name in args.tasks:
        destination = out_dir / name / "validation.jsonl"
        # The official UUID multikey generator can undershoot the target by
        # about 25% for some samples even with the requested 8K setting.
        minimum_fraction = 0.75 if name == "niah_multikey_3" else 0.9
        if destination.exists():
            rows = read_rows(destination)
            if len(rows) == args.num_samples and all(
                row.get("length_w_model_temp", 0) >= args.context_window * minimum_fraction
                for row in rows
            ):
                print(f"{name}: verified existing {len(rows)} samples", flush=True)
                continue
            destination.unlink()
        task_cfg = configs[name]
        base_cfg = constants[task_cfg["task"]]
        prompt = templates[args.template].format(task_template=base_cfg["template"])
        prompt += base_cfg.get("answer_prefix", "")
        script = repo / "scripts/data/synthetic" / f"{task_cfg['task']}.py"
        command = [
            sys.executable, str(script), "--save_dir", str(out_dir),
            "--save_name", name, "--subset", "validation",
            "--tokenizer_path", str(tokenizer_path), "--tokenizer_type", "hf",
            "--max_seq_length", str(args.context_window),
            "--tokens_to_generate", str(base_cfg["tokens_to_generate"]),
            "--num_samples", str(args.num_samples),
            "--random_seed", str(args.seed), "--template", prompt,
        ]
        for key, value in task_cfg["args"].items():
            command.extend([f"--{key}", str(value)])
        subprocess.run(command, check=True)
        rows = read_rows(destination)
        if len(rows) != args.num_samples or any(
            row.get("length_w_model_temp", 0) < args.context_window * minimum_fraction
            for row in rows
        ):
            raise ValueError(f"{name}: generated rows do not reach the requested context length")
        print(f"{name}: verified {len(rows)} samples", flush=True)


if __name__ == "__main__":
    main()
