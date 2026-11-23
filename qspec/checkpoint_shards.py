"""Safetensors single-file/index inventories without loading any model tensors."""
from __future__ import annotations
import json
from contextlib import ExitStack
from pathlib import Path
from .marlin_gate import header


def inventory(directory):
    root=Path(directory).resolve();index=root/'model.safetensors.index.json';single=root/'model.safetensors'
    mapping={};headers={}
    if index.exists():
        names=json.loads(index.read_text())['weight_map']
        if not names or any(not isinstance(v,str) for v in names.values()):raise ValueError('Invalid weight map')
        files=sorted({root/v for v in names.values()});manifest=[index]
    else:
        files=[single];manifest=[];names=None
    for path in files:
        if path.parent!=root or path.suffix!='.safetensors' or not path.is_file():raise ValueError('Invalid/missing checkpoint shard')
        for name,entry in header(path).items():
            if name in mapping:raise ValueError('Duplicate tensor across shards')
            mapping[name]=str(path);headers[name]=entry
    if names is not None and (set(names)!=set(mapping) or any(root/names[n]!=Path(p) for n,p in mapping.items())):
        raise ValueError('Shard index differs from tensor headers')
    return dict(tensors=mapping,files=[str(p) for p in manifest+files]),headers


class TensorReader:
    """Open the exact planned files; tensor retrieval stays lazy and on CPU."""
    def __init__(self,description):self.description=description
    def __enter__(self):
        from safetensors import safe_open
        self.stack=ExitStack();self.readers={}
        try:
            for path in sorted(set(self.description['tensors'].values())):
                self.readers[path]=self.stack.enter_context(safe_open(path,framework='pt',device='cpu'))
        except BaseException:self.stack.close();raise
        return self
    def get_tensor(self,name):return self.readers[self.description['tensors'][name]].get_tensor(name)
    def __exit__(self,*args):return self.stack.__exit__(*args)
