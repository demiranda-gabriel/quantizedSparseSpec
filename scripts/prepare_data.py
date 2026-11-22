"""Cache T0.2 inputs without loading weights, then write a reproducible gate report.

From final_project/:
  uv run --project code/envs/hf python code/scripts/prepare_data.py --out results/T0.2
Compute/offline recheck:
  uv run --project code/envs/hf python code/scripts/prepare_data.py --verify-only --out results/T0.2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from qspec.data import (DATASETS, DEFAULT_DEV_SEED, MODEL_IDS, format_prompt, hf_home,
                        load_benchmark, load_tokenizer, math_development_split, prepared_path,
                        prompt_messages)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def pin_revisions(home: Path) -> dict:
    from huggingface_hub import HfApi
    path = home / "qspec_manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {
        "version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {}, "models": {},
    }
    api = HfApi()
    for repo_id in dict.fromkeys(spec.repo_id for spec in DATASETS.values()):
        if repo_id not in manifest["datasets"]:
            info = api.dataset_info(repo_id, timeout=30)
            manifest["datasets"][repo_id] = {"revision": info.sha}
            write_json(path, manifest)
    for model_id in MODEL_IDS:
        if model_id not in manifest["models"]:
            info = api.model_info(model_id, timeout=30)
            weights = [f.rfilename for f in info.siblings if f.rfilename.endswith(".safetensors")]
            if not weights:
                raise RuntimeError(f"No safetensors weights listed for {model_id}")
            manifest["models"][model_id] = {"revision": info.sha, "weight_files": weights}
            write_json(path, manifest)
    return manifest


def cache_datasets(home: Path, manifest: dict) -> None:
    from datasets import DownloadConfig, load_dataset
    for name, spec in DATASETS.items():
        revision = manifest["datasets"][spec.repo_id]["revision"]
        destination = prepared_path(name, revision, home)
        if destination.is_dir():
            print(f"Prepared split already cached: {name} @ {revision}", flush=True)
            continue
        print(f"Caching {name} @ {revision}", flush=True)
        dataset = load_dataset(
            spec.repo_id, name=spec.config, split=spec.split, revision=revision,
            cache_dir=str(home / "datasets"),
            download_config=DownloadConfig(cache_dir=str(home / "downloads")),
        )
        if len(dataset) != spec.count:
            raise ValueError(f"{name}: expected {spec.count}, got {len(dataset)}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + f".incomplete-{os.getpid()}")
        try:
            dataset.save_to_disk(str(temporary))
            temporary.rename(destination)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)


def cache_models(home: Path, manifest: dict, *, weights: bool) -> dict:
    from huggingface_hub import snapshot_download
    allow_patterns = ["config.json", "generation_config.json", "tokenizer*", "vocab.json",
                      "merges.txt", "chat_template*", "special_tokens_map.json", "added_tokens.json"]
    if weights:
        allow_patterns += ["*.safetensors", "model.safetensors.index.json"]
    report = {}
    for model_id in MODEL_IDS:
        pin = manifest["models"][model_id]
        print(f"Caching {model_id} @ {pin['revision']} (weights={weights})", flush=True)
        snapshot = Path(snapshot_download(
            model_id, revision=pin["revision"], cache_dir=str(home / "hub"),
            allow_patterns=allow_patterns, max_workers=2,
        ))
        missing = [name for name in pin["weight_files"] if not (snapshot / name).is_file()]
        if weights and missing:
            raise FileNotFoundError(f"Incomplete {model_id} weights: {missing}")
        report[model_id] = {"revision": pin["revision"], "snapshot": str(snapshot),
                            "weights_complete": not missing, "missing_weights": missing}
        write_json(home / "qspec_model_cache.json", report)
    return report


def check_gate(home: Path, out: Path) -> dict:
    """Real-data gate; reads prepared data and tokenizers with offline flags."""
    out.mkdir(parents=True, exist_ok=True)
    first = {name: load_benchmark(name, cache_dir=home) for name in DATASETS}
    second = {name: load_benchmark(name, cache_dir=home) for name in DATASETS}
    if first != second:
        raise AssertionError("Repeated benchmark loads differed")
    problems = [problem for values in first.values() for problem in values]
    if len({p.problem_id for p in problems}) != 560:
        raise AssertionError("Expected 560 distinct IDs")
    dev, held_out = math_development_split(first["math500"])
    if (len(dev), len(held_out)) != (100, 400):
        raise AssertionError("Incorrect development/held-out sizes")
    counts = {name: len(values) for name, values in first.items()}
    if counts != {name: spec.count for name, spec in DATASETS.items()}:
        raise AssertionError(f"Incorrect source counts: {counts}")
    prompts = {}
    for model_id in MODEL_IDS:
        tokenizer = load_tokenizer(model_id, cache_dir=home, offline=True)
        rendered = format_prompt(dev[0], tokenizer)
        ids = format_prompt(dev[0], tokenizer, tokenize=True)
        # These pinned Qwen3 templates enable thinking by leaving the assistant
        # prefix open. The MODEL emits <think>; enable_thinking=False instead
        # inserts an empty closed thinking block. Do not add our own tags.
        disabled = tokenizer.apply_chat_template(
            prompt_messages(dev[0]), tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        if not rendered.endswith("<|im_start|>assistant\n"):
            raise AssertionError(f"{model_id}: unexpected native assistant prefix")
        if not disabled.startswith(rendered) or "</think>" not in disabled[len(rendered):]:
            raise AssertionError(f"{model_id}: thinking-enabled/disabled templates do not differ as expected")
        if ids != tokenizer(rendered, add_special_tokens=False)["input_ids"]:
            raise AssertionError(f"{model_id}: text/tokenized chat templates differ")
        prompts[model_id] = {"text": rendered, "n_tokens": len(ids),
                            "enable_thinking": True,
                            "disabled_thinking_suffix": disabled[len(rendered):]}
    report = {
        "gate": "PASS", "checked_utc": datetime.now(timezone.utc).isoformat(),
        "counts": counts, "unique_problem_ids": 560, "repeated_loads_equal": True,
        "development_seed": DEFAULT_DEV_SEED, "development_count": len(dev),
        "held_out_count": len(held_out), "development_levels": dict(Counter(p.meta["level"] for p in dev)),
        "development_ids": [p.problem_id for p in dev],
        "held_out_ids": [p.problem_id for p in held_out],
        "all_ids_sha256": hashlib.sha256("\n".join(p.problem_id for p in problems).encode()).hexdigest(),
        "prompt_problem_id": dev[0].problem_id, "prompts": prompts,
        "manifest": json.loads((home / "qspec_manifest.json").read_text()),
    }
    write_json(out / "gate.json", report)
    for filename, records in [("problems.jsonl", problems), ("development.jsonl", dev), ("held_out.jsonl", held_out)]:
        with (out / filename).open("w") as stream:
            for problem in records:
                stream.write(json.dumps(problem._asdict(), ensure_ascii=False) + "\n")
    text = ("# T0.2 real-data gate\n\nPASS (owner evidence; reviewer sign-off pending).\n\n"
            f"Counts: {counts}. Repeated loads equal; 560 unique IDs. "
            f"MATH split: 100 development / 400 held out; seed {DEFAULT_DEV_SEED}.\n\n")
    for model_id, prompt in prompts.items():
        text += f"## {model_id} ({prompt['n_tokens']} prompt tokens)\n\n```text\n{prompt['text']}\n```\n\n"
    (out / "gate.md").write_text(text)
    print(json.dumps({key: value for key, value in report.items()
                      if key in {"gate", "counts", "development_count", "held_out_count", "all_ids_sha256"}}, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-weights", action="store_true", help="Cache data/tokenizers only; weights can be resumed later")
    parser.add_argument("--verify-only", action="store_true", help="Run the real-data gate using the existing cache only")
    args = parser.parse_args()
    home = hf_home(args.cache_dir)
    # This entry point needs tokenizers and datasets only. Avoid importing the
    # model/CUDA stack just to inspect prompts on a memory-limited login node.
    os.environ.setdefault("USE_TORCH", "0")
    os.environ["HF_HOME"] = str(home)
    os.environ["HF_HUB_CACHE"] = str(home / "hub")
    home.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        manifest = pin_revisions(home)
        cache_datasets(home, manifest)
        cache_models(home, manifest, weights=False)
    check_gate(home, args.out)
    # Record the small, immediately useful gate before the larger resumable download.
    if not args.verify_only and not args.skip_weights:
        cache_models(home, manifest, weights=True)


if __name__ == "__main__":
    main()
