"""D2 accounting tests; no CUDA or native engine imports."""
import json
import pytest
from qspec.sparsespec_check import acceptance, compare_tokens, fingerprint, round_accounting, validate_gate


def row(**kw):
    return round_accounting(**(dict(proposed=3, output=[4,5,6,7],prefix_length=110,
                                   prompt_length=100,cap=20,eos_ids={9})|kw))


def test_native_bonus_and_recent_convention():
    r = row()
    assert (r['native_n_accepted'],r['native_n_appended'],r['native_recent_count']) == (3,4,5)
    assert r['appended_bonus'] and not r['appended_correction']


def test_rejection_correction():
    r = row(output=[4,7])
    assert r['n_accepted'] == 1 and r['appended_correction']


def test_accepted_eos_stops_before_correction():
    r = row(output=[4,9,6,7])
    assert r['canonical_output_token_ids'] == [4,9]
    assert r['n_accepted'] == 2 and r['terminal_reason'] == 'eos'
    assert not r['appended_bonus'] and not r['appended_correction']
    assert r['native_n_appended'] == 4


def test_correction_eos():
    r = row(output=[4,9])
    assert r['appended_correction'] and r['terminal_reason'] == 'eos'


def test_cap_clipping_keeps_native_work():
    r = row(cap=12)
    assert r['canonical_output_token_ids'] == [4,5]
    assert r['n_appended'] == 2 and r['native_n_appended'] == 4
    assert r['terminal_reason'] == 'cap' and not r['appended_bonus']


def test_after_native_missed_eos():
    r = row(after_terminal=True)
    assert r['n_appended'] == 0 and r['terminal_reason'] == 'post_terminal'
    assert r['native_n_appended'] == 4


@pytest.mark.parametrize('output',[[],[1,2,3,4,5]])
def test_reject_bad_verifier_output(output):
    with pytest.raises(ValueError): row(output=output)


def test_acceptance_exports_steady_subset():
    rows = [row(),row(cap=12),row(proposed=2,output=[4,5,6])]
    result = acceptance(rows,3)
    assert result['all_native_rounds']['E_R'] == 3
    assert result['all_native_rounds']['native_E_R'] == 11/3
    assert result['steady_nonterminal_full_k']['rounds'] == 1
    assert result['steady_nonterminal_full_k']['E_R'] == 4


def test_strict_parity_never_hides_eos():
    result = compare_tokens({'p':[4,9]},{'p':[4]},[9])
    assert result['gate'] == 'FAIL' and result['mismatches'][0]['eos_only_diagnostic']
    assert compare_tokens({'p':[4,9]},{'p':[4,9]},[9])['gate'] == 'PASS'


def test_parity_rejects_missing_problems():
    with pytest.raises(ValueError): compare_tokens({'p':[1]}, {},[9])


def test_d1_gate(tmp_path):
    with pytest.raises(RuntimeError): validate_gate(tmp_path)
    (tmp_path/'DONE').touch()
    (tmp_path/'kernel_gate.json').write_text(json.dumps(dict(gate='FAIL',capability=[8,0])))
    with pytest.raises(RuntimeError): validate_gate(tmp_path)
    (tmp_path/'kernel_gate.json').write_text(json.dumps(dict(gate='PASS',capability=[8,0])))
    assert validate_gate(tmp_path)['gate'] == 'PASS'


def test_fingerprint_ignores_key_order():
    assert fingerprint(dict(a=1,b=2)) == fingerprint(dict(b=2,a=1))
