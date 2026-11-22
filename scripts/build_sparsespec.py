"""D1 offline compute-node bootstrap. --dry-run is safe on a login node."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qspec.sparsespec_build import assert_compute_node, assert_cuda_major, build_environment, source_revisions

PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-jobs", type=int, default=3)
    parser.add_argument("--cuda-home", type=Path, default=None)
    parser.add_argument("--native-prefix", type=Path, default=PROJECT / "build_cache/sparsespec/native")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    third_party = PROJECT / "code/third_party"
    revisions = source_revisions(third_party)
    env = build_environment(PROJECT, args.native_prefix.resolve(), max_jobs=args.max_jobs, cuda_home=args.cuda_home)
    python = PROJECT / "code/envs/sparsespec/.venv/bin/python"
    child = PROJECT / "code/scripts/sparsespec_kernel_smoke.py"
    uv = shutil.which("uv")
    steps = [
        [str(python), str(child), "--stage-only", "--out", str(args.out.resolve())],
        [uv or "uv", "pip", "install", "--python", str(python), "--offline", "--no-deps",
         "--no-build-isolation", "--editable", str(third_party / "flashinfer-ai")],
        [str(python), str(child), "--out", str(args.out.resolve())],
    ]
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), sources=revisions,
                  python=str(python), environment_ready=python.is_file(), steps=steps,
                  environment={key: env.get(key) for key in ["TORCH_CUDA_ARCH_LIST", "MAX_JOBS",
                               "CUDA_HOME", "INSTALL_PREFIX", "FLASHINFER_WORKSPACE_BASE", "LD_LIBRARY_PATH"]})
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("SparseSpec", "flashinfer-ai"):
        patch = subprocess.check_output(["git", "-C", str(third_party / name), "diff", "--binary"], text=True)
        (args.out / f"{name}.patch").write_text(patch)
    (args.out / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.dry_run:
        print(json.dumps(report, indent=2), flush=True)
        return
    assert_compute_node()
    if not python.is_file() or not uv:
        raise RuntimeError("Stage the wheel-only D1 environment with Claude before submitting a GPU build")
    if not env.get("CUDA_HOME") or not (Path(env["CUDA_HOME"]) / "include/cuda.h").is_file():
        raise RuntimeError("CUDA toolkit headers not found; load the compute-node CUDA module or pass --cuda-home")
    (args.out / "DONE").unlink(missing_ok=True)
    try:
        runtime_cuda = subprocess.check_output(
            [str(python), "-c", "import torch; print(torch.version.cuda)"],
            env=env, text=True).strip()
        assert_cuda_major(runtime_cuda, Path(env["CUDA_HOME"]))
        for index, command in enumerate(steps, start=1):
            print(f"D1 step {index}: {command}", flush=True)
            with (args.out / f"step{index}.log").open("a") as log:
                subprocess.run(command, env=env, cwd=third_party / "SparseSpec", check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        with (args.out / "environment.freeze.txt").open("w") as stream:
            subprocess.run([uv, "pip", "freeze", "--python", str(python)], env=env,
                           check=True, stdout=stream)
        (args.out / "FAILED.json").unlink(missing_ok=True)
        (args.out / "DONE").write_text("PASS: SM80 kernel build/load and smoke checks; D2 model gate remains pending.\n")
    except BaseException as error:
        (args.out / "FAILED.json").write_text(json.dumps(dict(error=repr(error), sources=revisions), indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
