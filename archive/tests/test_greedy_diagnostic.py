from types import SimpleNamespace

import numpy as np

from qspec_archive.greedy_diagnostic import compare_records, logit_info, query_rows


def record(v, emitted):
    return dict(logit_info(v, 'torch.bfloat16', 0, 1), status='captured',
                original_prefix_matches=True, original_emission_matches=True,
                emitted_token=emitted)


def test_bfloat_rounding_scale_and_lowest_token_tie():
    r = logit_info([32., 32., 31.75], 'torch.bfloat16', 0, 1)
    assert r['top_logit_ulp'] == .25
    assert r['argmax'] == 0 and r['ties_at_max'] == 2
    assert r['top2_margin'] == 0


def test_decode_and_verify_rows_predict_generated_positions():
    reqs = [SimpleNamespace(len_input=100), SimpleNamespace(len_input=200)]
    rows = query_rows(dict(token_indptr=[0, 1, 10], pos_offsets=[158, 259]), reqs)
    assert rows[0]['generated_index'] == 59
    assert [r['generated_index'] for r in rows[1:]] == list(range(60, 69))
    assert [r['local_row'] for r in rows[1:]] == list(range(9))


def test_prefill_mapping_includes_negative_generated_positions():
    rows = query_rows(dict(token_indptr=[0, 3], pos_offsets=[96]),
                      [SimpleNamespace(len_input=100)])
    assert [r['generated_index'] for r in rows] == [-3, -2, -1]


def test_emit_must_equal_dense_argmax():
    a, b = np.array([32., 31.75]), np.array([31.75, 32.])
    result = compare_records(record(a, 0), record(b, 0), a, b)
    assert result['classification'] == 'emitted_token_not_dense_target_argmax'


def test_prefix_mismatch_cannot_be_called_a_tie():
    a = np.array([32., 32.])
    f, s = record(a, 0), record(a, 0)
    s['original_prefix_matches'] = False
    assert compare_records(f, s, a, a)['classification'] == 'replay_prefix_not_reproduced'


def test_margin_triage_never_passes_gate_and_calibrates_batch_flip():
    a, b = np.array([32., 31.75]), np.array([31.75, 32.])
    result = compare_records(record(a, 0), record(b, 1), a, b, record(b, 1), b)
    assert result['near_margin_candidate']
    assert result['full_batch_control_argmax_flip']
    assert result['logit_delta']['max_abs'] == .25
    assert result['strict_gate'] == 'FAIL (unchanged)'


def test_large_margin_requires_investigation():
    a, b = np.array([32., 29.]), np.array([29., 32.])
    result = compare_records(record(a, 0), record(b, 1), a, b)
    assert not result['near_margin_candidate']


def test_non_reproduced_output_stays_unresolved():
    a = np.array([32., 32.])
    f, s = record(a, 0), record(a, 0)
    s['original_emission_matches'] = False
    assert compare_records(f, s, a, a)['classification'] == 'original_emission_not_reproduced'
