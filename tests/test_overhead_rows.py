import pytest
import torch
from qspec.overhead_rows import sampling_index
from qspec.real_sampling import sample_uniform


@pytest.mark.parametrize('rows,extent', [(list(range(8)), 8), (list(range(4, 40, 5)), 40),
                                         ([1, 8, 15, 17], 22), ([7], 31), ([], 4)])
def test_sampling_rows_keep_draws_and_output_positions(rows, extent):
    random = torch.Generator().manual_seed(812)
    probs = torch.rand(extent, 37, generator=random)
    probs = probs / probs.sum(-1, keepdim=True)
    uniforms = torch.rand(len(rows), generator=random, dtype=torch.float64)
    reference = torch.tensor(rows, dtype=torch.long)
    actual = sampling_index(rows, extent, 'cpu')
    assert torch.equal(probs[reference], probs[actual])
    if rows:
        expected = torch.zeros(extent, dtype=torch.long)
        candidate = expected.clone()
        expected[reference] = sample_uniform(probs[reference], uniforms)
        candidate[actual] = sample_uniform(probs[actual], uniforms)
        assert torch.equal(expected, candidate)
