"""Files that the run and validation scripts load by path, not by import, must exist in this checkout.

An ordinary import check does not see them: scripts/trace_sparse_replay.py loads qspec/path_conditioned.py
with importlib from a file name, and the planner names scripts and data files as strings.
"""
import ast
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_validator_modules_are_present_and_importable():
    import qspec.path_conditioned as audit   # also imports path_state, native_gate2, native_preservation
    assert hasattr(audit, 'strata')
    source = (REPO / 'scripts/trace_sparse_replay.py').read_text()
    for name in re.findall(r"SOURCE/'([^']+\.py)'", source):
        assert (REPO / name).is_file(), name
    for module in re.findall(r"from scripts\.(\w+) import", source):
        assert (REPO / 'scripts' / (module + '.py')).is_file(), module


def test_planner_names_existing_scripts_and_workloads():
    source = (REPO / 'experiments/poster/plan.py').read_text()
    ast.parse(source)
    for name in re.findall(r"'/(scripts/\w+\.py)'", source):
        assert (REPO / name).is_file(), name
    for name in ('qwen3_8b', 'qwen3_8b_cap16384', 'qwen3_1p7b'):
        assert (REPO / 'experiments/poster/data/workloads' / (name + '.json')).is_file(), name


def test_committed_workloads_pass_the_engine_fingerprint_check():
    from qspec.real_workload import fp
    for path in sorted((REPO / 'experiments/poster/data/workloads').glob('*.json')):
        workload = json.loads(path.read_text())
        assert fp({k: v for k, v in workload.items() if k != 'fingerprint'}) == workload['fingerprint'], path.name
        assert len(workload['entries']) in (30, 60)
