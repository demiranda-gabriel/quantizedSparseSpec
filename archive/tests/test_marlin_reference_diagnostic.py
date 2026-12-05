"""Diagnostic reporting must retain the frozen gate, including outlier/nonfinite failures."""
import importlib.util
import json
from pathlib import Path
import pytest
import torch

spec=importlib.util.spec_from_file_location('marlin_reference_probe',Path(__file__).resolve().parents[1]/'scripts/diagnose_marlin_reference.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)


def test_identical_outputs_and_zero_norm_are_finite_and_serializable():
    value=probe.metrics(torch.zeros((2,3)),torch.zeros((2,3)))
    assert value['exact'] and value['passes_frozen_dense_tolerance'] and value['relative_l2']==0
    json.dumps(value,allow_nan=False)


def test_reference_outlier_is_reported_as_a_failure_without_loosening():
    result=probe.metrics(torch.tensor([[1.,4.]]),torch.tensor([[1.,3.5]]))
    assert not result['passes_frozen_dense_tolerance'] and result['max_scaled_error']>1
    assert result['worst_index']==[0,1] and result['worst_got']==4.


def test_nonfinite_and_wrong_shape_rejected():
    with pytest.raises(ValueError):probe.metrics(torch.tensor([float('nan')]),torch.ones(1))
    with pytest.raises(ValueError):probe.metrics(torch.ones(2),torch.ones(1))


def test_diagnostic_creates_nested_output_and_preserves_evidence(tmp_path):
    out=tmp_path/'not_yet_created'/'nested';report=dict(status='DIAGNOSTIC_ONLY_NOT_A_GATE',cases=[])
    probe.save_diagnostic(out,report)
    assert json.loads((out/'diagnostic.json').read_text())==report
    with pytest.raises(ValueError,match='Preserve existing'):probe.save_diagnostic(out,report)
    with pytest.raises(ValueError,match='cannot publish a gate'):probe.save_diagnostic(tmp_path/'not_a_gate',dict(status='PASS'))
