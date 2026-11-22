"""CPU-safe D1 source checks, native-prefix staging, and build environment."""

from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path

PINS = {
    "SparseSpec": "5c9616c9af109ecec0fdf193221d3f5be6f05922",
    "flashinfer-ai": "fd1c44a4f76431e019f796ba561c786edf5e8e7f",
    "SparseSpec/3rdparty/raft": "c12777506b609275681b95fb147d8625fc452345",
}


def source_revisions(third_party: Path) -> dict[str, str]:
    result = {}
    for name, expected in PINS.items():
        actual = subprocess.check_output(
            ["git", "-C", str(third_party / name), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected:
            raise ValueError(f"{name}: expected {expected}, found {actual}")
        result[name] = actual
    for header in [third_party / "flashinfer-ai/3rdparty/cutlass/include/cutlass/cutlass.h",
                   third_party / "flashinfer-ai/3rdparty/spdlog/include/spdlog/spdlog.h",
                   third_party / "SparseSpec/3rdparty/raft/cpp/include/raft/matrix/detail/select_k.cuh"]:
        if not header.is_file():
            raise FileNotFoundError(f"Missing initialized submodule header: {header}")
    return result


def assert_compute_node(hostname: str | None = None) -> None:
    host = hostname or socket.gethostname()
    if "login" in host.lower():
        raise RuntimeError(f"CUDA build refused on login host {host}; use the hqb GPU command")


def build_environment(project: Path, prefix: Path, *, max_jobs: int = 3,
                      cuda_home: Path | None = None) -> dict[str, str]:
    if not 1 <= max_jobs <= 3:
        raise ValueError("D1 must use 1–3 CPUs under the current GPU-lane protocol")
    env = dict(os.environ)
    cache = project / "build_cache" / "sparsespec"
    env.update(TORCH_CUDA_ARCH_LIST="8.0", MAX_JOBS=str(max_jobs),
               CMAKE_BUILD_PARALLEL_LEVEL=str(max_jobs), OMP_NUM_THREADS=str(max_jobs),
               OPENBLAS_NUM_THREADS=str(max_jobs), HF_HOME=str(project / "hf_cache"),
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled",
               FLASHINFER_WORKSPACE_BASE=str(cache), TORCH_EXTENSIONS_DIR=str(cache / "torch"),
               CUDA_CACHE_PATH=str(cache / "cuda"), UV_CACHE_DIR=str(cache / "uv"),
               INSTALL_PREFIX=str(prefix), TOKENIZERS_PARALLELISM="false")
    env["PYTHONPATH"] = os.pathsep.join([str(project / "code"), str(project / "code/third_party/SparseSpec")])
    # HQ may inherit NVHPC CC/CXX and omit the direct child's environment bin.
    # The real D1 retries exposed both failures (nvcc host compiler and ninja).
    env["PATH"] = str(project / "code/envs/sparsespec/.venv/bin") + os.pathsep + env["PATH"]
    for key, choices in {"CC": ("gcc-14", "gcc"), "CXX": ("g++-14", "g++")}.items():
        compiler = next((shutil.which(name) for name in choices if shutil.which(name)), None)
        if compiler is None:
            raise RuntimeError(f"GNU host compiler required for D1/D2: {choices}")
        env[key] = compiler
    env["CUDAHOSTCXX"] = env["CXX"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(prefix / "lib"), env.get("LD_LIBRARY_PATH")]))
    env.pop("USE_TORCH", None)
    # Torch is cu128. The NVHPC umbrella currently selects CUDA 13, whose
    # libcudart.so.13 is absent from the wheel runtime and broke the real gate.
    candidates = [cuda_home, Path("/soft/compilers/cudatoolkit/cuda-12.8.0"),
                  Path("/soft/compilers/cudatoolkit/cuda-12.8.1"),
                  Path(env["CUDA_HOME"]) if env.get("CUDA_HOME") else None]
    nvcc = shutil.which("nvcc")
    if nvcc:
        root = Path(nvcc).resolve().parent.parent
        candidates += [root, root.parent / "cuda"]
    for candidate in candidates:
        if candidate is not None and (candidate / "include/cuda.h").is_file():
            env["CUDA_HOME"] = str(candidate.resolve())
            env["PATH"] = str(candidate / "bin") + os.pathsep + env["PATH"]
            env["LD_LIBRARY_PATH"] = str(candidate / "lib64") + os.pathsep + env["LD_LIBRARY_PATH"]
            break
    return env


def assert_cuda_major(torch_cuda: str | None, toolkit: Path) -> None:
    """Refuse an incompatible compiler/runtime before a JIT build can occur."""
    header = (toolkit / "include/cuda.h").read_text()
    match = re.search(r"^#define\s+CUDA_VERSION\s+(\d+)", header, re.MULTILINE)
    if not match or not torch_cuda:
        raise RuntimeError("Cannot establish CUDA toolkit and Torch runtime versions")
    compiler_major = int(match[1]) // 1000
    runtime_major = int(torch_cuda.split(".")[0])
    if compiler_major != runtime_major:
        raise RuntimeError(f"CUDA major mismatch: toolkit {compiler_major}, Torch runtime {torch_cuda}")


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f"Refusing to overwrite native-prefix entry: {target}")
        return
    target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def installed_native_files() -> dict[str, list[Path]]:
    result = {}
    for name in ("librmm-cu12", "rapids-logger"):
        package = importlib.metadata.distribution(name)
        # Preserve shared-library alias filenames (SONAME symlinks), not only
        # their resolved targets; the dynamic loader may need both names.
        result[name] = [Path(package.locate_file(path)).absolute() for path in package.files or []]
    return result


def stage_raft_headers(prefix: Path, raft: Path, templates: list[Path]) -> dict:
    source = raft / "cpp/include/raft"
    target = prefix / "include/raft"
    # RAFT's CMake invokes rapids_logger.create_logger_macros(RAFT,
    # "raft::default_logger()", ...). Reproduce those two substitutions from
    # the installed official template, without configuring/fetching all RAFT.
    needs_generated = (source / "core/logger.hpp").is_file() and not (source / "core/logger_macros.hpp").is_file()
    if not needs_generated:
        _link(source, target)
        return {"raft_source": str(source.resolve()), "generated_logger_macros": None}
    if len(templates) != 1:
        raise FileNotFoundError("Expected one installed rapids_logger logger_macros.hpp.in template")
    template = templates[0]
    rendered = template.read_text().replace("@_RAPIDS_LOGGER_MACRO_PREFIX@", "RAFT").replace(
        "@_RAPIDS_LOGGER_DEFAULT_LOGGER@", "raft::default_logger()")
    if re.search(r"@[A-Za-z_][A-Za-z_0-9]*@", rendered):
        raise ValueError("Unresolved variable in official logger template")
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f"Unexpected RAFT prefix link: {target}")
        target.unlink()
    target.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        if child.name != "core":
            _link(child, target / child.name)
    core = target / "core"
    core.mkdir(exist_ok=True)
    for child in (source / "core").iterdir():
        _link(child, core / child.name)
    generated = core / "logger_macros.hpp"
    if generated.is_symlink():
        raise ValueError("Generated header must live in build overlay, not upstream")
    temporary = generated.with_suffix(".hpp.tmp")
    temporary.write_text(rendered)
    temporary.replace(generated)
    return {"raft_source": str(source.resolve()), "generated_logger_macros": str(generated),
            "logger_template": str(template)}


def stage_native(prefix: Path, raft: Path, packages: dict[str, list[Path]]) -> dict:
    """Expose actual wheel headers/libs in the prefix expected by upstream JIT.

    No CMake fetches, dummy libraries, source edits, or compilation. Inputs remain
    owned by their checkout/package; an overlay adds only the logger header
    generated from the official installed template, alongside source symlinks.
    """
    templates = [path for files in packages.values() for path in files
                 if path.name == "logger_macros.hpp.in" and path.is_file()]
    raft_report = stage_raft_headers(prefix, raft, templates)
    public_namespaces = {"rmm", "rapids", "rapids_logger", "nvtx3"}
    nested_includes = set()
    for files in packages.values():
        includes = set()
        for path in files:
            if not path.is_file():
                continue
            # RMM vendors libcudacxx under include/rapids/.../libcxx/include.
            # The nearest directory named include is NOT the public include
            # root: flattening it shadows host headers such as <cmath>.
            for parent in path.parents:
                if parent.name == "include":
                    if any((parent / name).is_dir() for name in public_namespaces):
                        includes.add(parent)
                    else:
                        nested_includes.add(parent)
            if ".so" in path.name:
                _link(path, prefix / "lib" / path.name)
        for include in sorted(includes):
            for child in include.iterdir():
                if child.name in public_namespaces:
                    _link(child, prefix / "include" / child.name)
    removed = []
    for child in (prefix / "include").iterdir():
        if child.is_symlink() and child.resolve().parent in nested_includes:
            removed.append(child.name)
            child.unlink()  # only our flattened wheel-header links; never the source files
    unversioned = prefix / "lib/librmm.so"
    if not unversioned.is_file():
        versions = sorted((prefix / "lib").glob("librmm.so.*"))
        if versions:
            _link(versions[-1], unversioned)
    for needed in [prefix / "include/raft/matrix/detail/select_k.cuh",
                   prefix / "include/rmm/device_uvector.hpp", unversioned]:
        if not needed.is_file():
            raise FileNotFoundError(f"Native prefix incomplete: {needed}")
    return {"prefix": str(prefix), "raft_header": str((prefix / "include/raft").resolve()),
            "rmm_library": str(unversioned.resolve()), "removed_flattened_headers": sorted(removed), **raft_report}
