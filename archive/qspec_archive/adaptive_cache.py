"""Round-switchable DRAFT/VERIFY attention for the adaptive engine; no native checkout edits.

One mutable `AttentionState` decides, for the forward being prepared or executed:
  draft_full     DRAFT rows read the whole context through the kernel's full-KV branch
                 (tag 0, as in `full_draft_cache`); otherwise the native sparse branch (tag 1);
  verify_scores  VERIFY rows are tagged 2 and their attention scores are recorded and
                 snapshotted (native Pillar path); otherwise tag 0 and no score pass;
  select_sparse  the round ends with the native budgeted selection; otherwise the request
                 keeps its whole context and no selected indices;
  scores         the forward runs the score rematerialization kernel. It is true only for a
                 VERIFY forward with verify_scores. Graph capture reads it too, so score and
                 plain graph banks are captured separately.
NORMAL rows (target-only decoding and prefill) always use tag 0 without scores.
The methods are installed on the live `PillarCachePtr` class before it is initialized,
inside the dedicated worker process, exactly like the fixed full-draft installation.
"""
from __future__ import annotations
import array

ATTENTION = 'adaptive_round_switch'
NORMAL_TAG = 0


class AdaptiveCacheError(RuntimeError):
    pass


def _require(value, message):
    if not value:
        raise AdaptiveCacheError(message)


class AttentionState:
    def __init__(self):
        self.draft_full = True
        self.verify_scores = False
        self.select_sparse = False
        self.scores = False

    def set_plan(self, plan):
        self.draft_full = plan.draft_full
        self.verify_scores = plan.verify_scores
        self.select_sparse = plan.select_sparse
        if self.select_sparse and not self.verify_scores:
            raise AdaptiveCacheError('Sparse selection requires recorded verification scores')


def install_adaptive_attention(pillar_cls, request_cls, state, *, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    torch = torch_module
    Status = request_cls.ReqExecType
    NORMAL, DRAFT, VERIFY, STALL = Status.NORMAL, Status.DRAFT, Status.VERIFY, Status.STALL
    if getattr(pillar_cls, 'FULL_DRAFT_ATTENTION', None) is not None:
        raise RuntimeError('A draft-attention variant is already installed')
    if getattr(pillar_cls, '_INITIALIZED', 0) == 1:
        raise RuntimeError('Install adaptive attention before cache class initialization')
    names = ('get_select_metadata', 'dispatch_prepare_fwd_metadata', 'dispatch_attn_fwd')
    for name in names:
        if name not in vars(pillar_cls):
            raise RuntimeError('Native Pillar method layout changed:' + name)
    native_select = vars(pillar_cls)['get_select_metadata']
    native_prepare = vars(pillar_cls)['dispatch_prepare_fwd_metadata'].__func__

    def full_prepare(cls, **kwargs):
        input_metadata = kwargs['input_metadata']
        input_metadata_tensors = kwargs['input_metadata_tensors']
        active_requests = kwargs['active_requests']
        device = kwargs['device']
        all_kv_indptr_host = input_metadata['all_kv_indptr']
        kv_len_host = input_metadata['kv_len_arr']
        _require(len(all_kv_indptr_host) == len(active_requests) + 1 == len(kv_len_host) + 1, 'Full-path metadata geometry differs')
        kv_indptr_host = array.array('i', [])
        request_type_host = array.array('i', [])
        verify_kv_indptr_host = array.array('i', [])
        for idx, request in enumerate(active_requests):
            status = request.status
            if status == DRAFT:
                ptr = request.kv_cache_ptr
                _require(ptr.len_selected_indices_gpu == 0, 'Full-attention DRAFT row carries sparse selected indices')
                _require(request.len_loading_kv_cache == len(ptr.indices) == ptr.len_kv_cache, 'Full-attention DRAFT row does not load its whole context')
            if status != STALL:
                _require(int(kv_len_host[idx]) == int(all_kv_indptr_host[idx + 1]) - int(all_kv_indptr_host[idx]),
                         'Full-path row KV length differs from its complete index extent')
            request_type_host.append(status.value if status == STALL else NORMAL_TAG)
            kv_indptr_host.append(all_kv_indptr_host[idx])
            verify_kv_indptr_host.append(0)
        kv_indptr_host.append(kv_indptr_host[-1] + active_requests[-1].len_loading_kv_cache)
        additional = {'kv_indptr': kv_indptr_host, 'verify_kv_indptr': verify_kv_indptr_host, 'request_type': request_type_host}
        tensors = {key: torch.frombuffer(arr, dtype=torch.int32).to(device, non_blocking=True) for key, arr in additional.items()}
        additional.update(dump_logits_len=0, flatten_indices_len=0)
        tensors.update(kv_indices=input_metadata_tensors['all_kv_indices'], dump_logits_len=0, flatten_indices_len=0,
                       flatten_indices=cls.draft_kv_indices_tensor_buf)
        input_metadata.update(additional)
        input_metadata_tensors.update(tensors)

    class AdaptiveMethods:
        def get_select_metadata(self, **config):
            if state.select_sparse:
                return native_select(self, **config)
            num_accepted_tokens = config['num_accepted_tokens'] + 1
            len_indices = len(self.indices)
            _require(self.page_size == 1, 'Adaptive cache requires page size 1')
            _require(len_indices == self.len_kv_cache, 'Live index length differs from KV length')
            self.len_loading_indices = len_indices
            self.len_selected_indices_gpu = 0
            return {'ptr': self.selected_indices_ptr, 'num_selected_tokens': 0,
                    'num_effective_kv_len': max(0, len_indices - num_accepted_tokens)}

        @classmethod
        def dispatch_prepare_fwd_metadata(cls, **kwargs):
            roles = {r.status for r in kwargs['active_requests']} - {STALL}
            _require(len(roles) == 1, 'Adaptive attention requires one live role per forward')
            role = next(iter(roles))
            native = (role == DRAFT and not state.draft_full) or (role == VERIFY and state.verify_scores)
            kwargs['input_metadata']['adaptive_path'] = 'native' if native else 'full'
            if native:
                return native_prepare(cls, **kwargs)
            return full_prepare(cls, **kwargs)

        @classmethod
        def dispatch_attn_fwd(cls, wrappers, attn_fwd_metadata, kv_pool, **kwargs):
            assert not kv_pool.vanilla_backend, 'vanilla backend not supported'
            q = kwargs['q']
            layer_idx = kwargs['layer_idx']
            out, lse = wrappers[0].run_attention(q, kv_pool._physical_mem_gpu[layer_idx], attn_fwd_metadata['kv_indices'],
                                                 attn_fwd_metadata['flatten_indices'][layer_idx], attn_fwd_metadata['request_type'])
            if state.scores:
                wrappers[0].rematerialize_scores(q, out, lse, kv_pool._physical_mem_gpu[layer_idx], attn_fwd_metadata['kv_indices'],
                                                 attn_fwd_metadata['request_type'], attn_fwd_metadata['verify_kv_indptr'],
                                                 attn_fwd_metadata['dump_logits'][layer_idx])
            return out

    replaced = {name: vars(pillar_cls)[name] for name in names}
    for name in names:
        setattr(pillar_cls, name, vars(AdaptiveMethods)[name])
    pillar_cls.FULL_DRAFT_ATTENTION = ATTENTION
    return dict(draft_attention=ATTENTION, replaced_methods=list(names), class_name=pillar_cls.__name__), replaced


def reset_full_context(ptr):
    """Cold-start state: the whole context is 'recent', nothing is selected."""
    _require(len(ptr.indices) == ptr.len_kv_cache, 'Cannot reset a cache with a provisional suffix')
    ptr.len_loading_indices = ptr.len_kv_cache
    ptr.len_selected_indices_gpu = 0
