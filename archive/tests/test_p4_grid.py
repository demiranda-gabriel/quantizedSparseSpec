from qspec import w4_draft

# The script installs the versioned manifest loader on qspec.w4_draft at import; undo it so other tests see the original.
_original_load_manifest = w4_draft.load_manifest
try:
    from scripts.benchmark_aligned_w4_v4 import grid_units
finally:
    w4_draft.load_manifest = _original_load_manifest
from qspec.full_draft_cache import DRAFT_ATTENTION


def test_requested_grid_is_complete_and_paired():
    units = []
    for stride, batches, contexts in (
        (8, (8, 16, 32, 64), (1024, 2048, 4096, 8192, 16384, 32768)),
        (4, (4, 8, 16), (1024, 2048, 4096, 8192, 16384)),
    ):
        for batch in batches:
            group = grid_units(batch, contexts, stride)
            for context in contexts:
                cell = [unit for unit in group if unit['context'] == context]
                assert len({unit['seed'] for unit in cell}) == 1
                assert [unit['arm'] for unit in cell] == ['bf16_full', 'bf16_sparse', 'w4_sparse', 'w4_full']
                assert all(unit['k'] == stride and unit['batch'] == batch for unit in cell)
                assert [unit.get('draft_attention') for unit in cell] == [None, None, None, DRAFT_ATTENTION]
            units.extend(group)
    assert len({(unit['k'], unit['name']) for unit in units}) == 156
