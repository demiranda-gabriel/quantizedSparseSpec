"""Select sampling rows without a synchronous device upload on regular layouts."""
import torch


def sampling_index(rows, extent, device):
    if rows == list(range(extent)):
        return slice(None)
    if len(rows) > 1:
        stride = rows[1] - rows[0]
        if stride > 0 and rows == list(range(rows[0], extent, stride)):
            return slice(rows[0], None, stride)
    return torch.tensor(rows, device=device, dtype=torch.long)


def layout(sampler, clip_length):
    active = sampler.scheduler.active_requests
    roles = {request.status.name for request in active}
    if len(roles) != 1 or roles == {'STALL'}:
        raise RuntimeError('Real sampler requires one live role')
    role = next(iter(roles))
    ptr = sampler.metadata['token_indptr']
    rows, requests, uniforms = [], [], []
    if role == 'DRAFT' and (len(active) != sampler.engine.batch or clip_length != len(active)):
        raise RuntimeError('Draft GEMM bank requires a full batch')
    for index, request in enumerate(active):
        if role in ('DRAFT', 'VERIFY') or request.len_kv_cache == request.len_token_ids:
            rows.append(index if role == 'DRAFT' else ptr[index + 1] - 1)
            requests.append(request)
            uniforms.append(sampler._draw(request, 'proposal' if role == 'DRAFT' else 'target', 1))
    return role, rows, requests, uniforms
