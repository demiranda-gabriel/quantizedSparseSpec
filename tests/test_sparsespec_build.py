import os
from pathlib import Path

import pytest

from qspec.sparsespec_build import assert_compute_node, assert_cuda_major, build_environment, stage_native, stage_raft_headers


def test_native_prefix_stages_real_headers_and_versioned_library_without_overwriting(tmp_path):
    raft = tmp_path / "raft"
    header = raft / "cpp/include/raft/matrix/detail/select_k.cuh"
    header.parent.mkdir(parents=True)
    header.write_text("// raft")
    wheel = tmp_path / "wheel"
    rmm = wheel / "librmm/include/rmm/device_uvector.hpp"
    lib = wheel / "librmm/lib64/librmm.so.25.10"
    logger = wheel / "rapids_logger/include/rapids_logger/logger.hpp"
    for path in [rmm, lib, logger]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test artifact; never loaded")
    alias = lib.parent / "librmm.so.25"
    alias.symlink_to(lib)
    packages = {"librmm-cu12": [rmm, lib, alias], "rapids-logger": [logger]}
    prefix = tmp_path / "prefix"
    first = stage_native(prefix, raft, packages)
    assert stage_native(prefix, raft, packages) == first
    assert (prefix / "include/rmm/device_uvector.hpp").read_text() == "test artifact; never loaded"
    assert (prefix / "include/raft").is_symlink()
    assert (prefix / "lib/librmm.so").resolve() == lib
    assert (prefix / "lib/librmm.so.25").is_file()
    (prefix / "include/rmm").unlink()
    (prefix / "include/rmm").mkdir()
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        stage_native(prefix, raft, packages)


def test_missing_real_rmm_is_not_satisfied_by_a_dummy_link(tmp_path):
    raft = tmp_path / "raft"
    (raft / "cpp/include/raft/matrix/detail").mkdir(parents=True)
    (raft / "cpp/include/raft/matrix/detail/select_k.cuh").write_text("// header")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        stage_native(tmp_path / "prefix", raft, {})
    assert not (tmp_path / "prefix/lib/librmm.so").exists()


def test_build_env_is_sm80_cpu_bounded_and_keeps_home(monkeypatch, tmp_path):
    before = os.environ.get("HOME")
    monkeypatch.setenv("USE_TORCH", "0")
    monkeypatch.setenv("CC", "nvc")
    monkeypatch.setenv("CXX", "nvc++")
    env = build_environment(tmp_path, tmp_path / "native", max_jobs=3)
    assert env["TORCH_CUDA_ARCH_LIST"] == "8.0" and env["MAX_JOBS"] == "3"
    assert env.get("HOME") == before and os.environ.get("HOME") == before
    assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"
    assert "USE_TORCH" not in env
    assert Path(env["CC"]).name in {"gcc", "gcc-14"}
    assert Path(env["CXX"]).name in {"g++", "g++-14"}
    assert env["CUDAHOSTCXX"] == env["CXX"]
    assert str(tmp_path / "code/envs/sparsespec/.venv/bin") in env["PATH"]
    assert str(tmp_path / "native/lib") in env["LD_LIBRARY_PATH"]
    with pytest.raises(ValueError, match="1–3"):
        build_environment(tmp_path, tmp_path / "native", max_jobs=8)


def test_compile_is_refused_on_login_hosts():
    for hostname in ["polaris-login-04", "POLARIS-LOGIN-01.alcf.anl.gov"]:
        with pytest.raises(RuntimeError, match="refused"):
            assert_compute_node(hostname)
    assert_compute_node("x3004c0s1b0n0")


def test_explicit_toolkit_carries_its_runtime_library_path(tmp_path):
    toolkit = tmp_path / "cuda"
    (toolkit / "include").mkdir(parents=True)
    (toolkit / "include/cuda.h").touch()
    env = build_environment(tmp_path, tmp_path / "native", cuda_home=toolkit)
    assert env["CUDA_HOME"] == str(toolkit)
    assert env["PATH"].startswith(str(toolkit / "bin") + os.pathsep)
    assert env["LD_LIBRARY_PATH"].startswith(str(toolkit / "lib64") + os.pathsep)


def test_cuda_major_must_match_torch_before_jit(tmp_path):
    (tmp_path / "include").mkdir()
    header = tmp_path / "include/cuda.h"
    header.write_text("#define CUDA_VERSION 12080\n")
    assert_cuda_major("12.8", tmp_path)
    assert_cuda_major("12.9", tmp_path)
    with pytest.raises(RuntimeError, match="Cannot establish"):
        assert_cuda_major(None, tmp_path)
    header.write_text("#define CUDA_VERSION 13000\n")
    with pytest.raises(RuntimeError, match="major mismatch"):
        assert_cuda_major("12.8", tmp_path)


def test_vendored_standard_headers_are_not_flattened_and_legacy_links_are_repaired(tmp_path):
    raft = tmp_path / "raft"
    (raft / "cpp/include/raft/matrix/detail").mkdir(parents=True)
    (raft / "cpp/include/raft/matrix/detail/select_k.cuh").touch()
    root = tmp_path / "wheel/include"
    rmm = root / "rmm/device_uvector.hpp"
    cmath = root / "rapids/cuda/std/detail/libcxx/include/cmath"
    lib = tmp_path / "wheel/lib/librmm.so.25"
    for path in (rmm, cmath, lib):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    prefix = tmp_path / "native"
    (prefix / "include").mkdir(parents=True)
    (prefix / "include/cmath").symlink_to(cmath)
    report = stage_native(prefix, raft, {"librmm-cu12": [rmm, cmath, lib]})
    assert report["removed_flattened_headers"] == ["cmath"]
    assert not (prefix / "include/cmath").exists()
    assert (prefix / "include/rapids/cuda/std/detail/libcxx/include/cmath").is_file()
    assert cmath.is_file()
    assert stage_native(prefix, raft, {"librmm-cu12": [rmm, cmath, lib]})["removed_flattened_headers"] == []


def test_generated_raft_logger_header_uses_official_template_in_build_overlay(tmp_path):
    raft = tmp_path / "raft"
    source = raft / "cpp/include/raft"
    (source / "core").mkdir(parents=True)
    (source / "core/logger.hpp").write_text('#include <raft/core/logger_macros.hpp>')
    (source / "matrix").mkdir()
    template = tmp_path / "logger_macros.hpp.in"
    template.write_text('#define @_RAPIDS_LOGGER_MACRO_PREFIX@_LOG_INFO(...) @_RAPIDS_LOGGER_DEFAULT_LOGGER@.info(__VA_ARGS__)')
    prefix = tmp_path / "native"
    (prefix / "include").mkdir(parents=True)
    (prefix / "include/raft").symlink_to(source)
    report = stage_raft_headers(prefix, raft, [template])
    rendered = Path(report['generated_logger_macros']).read_text()
    assert rendered == '#define RAFT_LOG_INFO(...) raft::default_logger().info(__VA_ARGS__)'
    assert not (source / 'core/logger_macros.hpp').exists()
    assert (prefix / 'include/raft/core/logger.hpp').is_symlink()
    assert (prefix / 'include/raft/matrix').is_symlink()
    assert stage_raft_headers(prefix, raft, [template]) == report
    with pytest.raises(FileNotFoundError, match='template'):
        stage_raft_headers(prefix, raft, [])
