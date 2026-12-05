"""Bounded local-only KV delta journal for reconstructible live-state diagnostics."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np
from qspec.generation import atomic_json
from qspec.w4_overlay import digest


class StorageLimit(RuntimeError):pass


class Budget:
    def __init__(self,root,limit):
        self.root=Path(root);self.limit=int(limit);self.used=0
        for p in self.root.rglob('*'):
            if p.is_file():self.used+=p.stat().st_blocks*512 if '_working' in p.parts else p.stat().st_size
        # Reserve controller/log/terminal-report space outside evidence writers.
        self.used+=8*1024**2
        if self.used>self.limit:raise StorageLimit('Existing diagnostic exceeds its64GiB budget')
    def reserve(self,n):
        n=int(n)
        if self.used+n>self.limit:raise StorageLimit(f'Counterexample storage budget:{self.used}+{n}>{self.limit}; diagnostic INCOMPLETE')
        self.used+=n
    def json(self,path,value):
        self.reserve(len(json.dumps(value).encode())+65536);atomic_json(path,value)
    def npz(self,path,**arrays):
        self.reserve(sum(a.nbytes for a in arrays.values())+65536);np.savez(path,**arrays)


class KVJournal:
    """Token-major uint16 BF16 patches; mutable mmap is scratch, not evidence."""
    def __init__(self,root,budget,capacity):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.work=self.root/'_working';self.work.mkdir(exist_ok=True)
        self.budget=budget;self.capacity=int(capacity);self.previous={};self.scratch_bytes=0
    def put(self,key,bits,directory,label):
        if bits.dtype!=np.uint16 or bits.ndim!=6 or len(bits)>self.capacity:raise ValueError('Invalid token-major BF16 state')
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);old=self.previous.get(key)
        if old is None:
            self.budget.reserve(65536);self.scratch_bytes+=65536
            name=hashlib.sha256(key.encode()).hexdigest()[:24]+'.npy';path=self.work/name
            mm=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint16,shape=(self.capacity,*bits.shape[1:]))
            old=dict(mm=mm,length=0,path=path,parent=None);self.previous[key]=old
        mm=old['mm'];n=len(bits);changed=[];previous=old['length'];row_bytes=int(np.prod(bits.shape[1:]))*2
        if n>previous:
            extra=(n-previous)*row_bytes;self.budget.reserve(extra);self.scratch_bytes+=extra
        for start in range(0,min(previous,n),128):
            end=min(previous,n,start+128);diff=(mm[start:end]!=bits[start:end]).reshape(end-start,-1).any(-1)
            changed.extend((np.flatnonzero(diff)+start).tolist())
        changed.extend(range(min(previous,n),n));parts=[]
        for part,start in enumerate(range(0,len(changed),256)):
            indices=np.asarray(changed[start:start+256],np.int32);values=bits[indices]
            path=directory/f'{label}_patch{part:04d}.npz';self.budget.npz(path,indices=indices,values=values)
            parts.append(dict(path=str(path.resolve()),sha256=digest(path),rows=len(indices)))
            mm[indices]=values
        mm.flush()
        value=dict(format='BF16_KV_TOKEN_MAJOR_DELTA_V1',key=key,length=n,shape=list(bits.shape),dtype='uint16_bfloat16_bits',
            parent=old['parent'],parts=parts,changed_rows=len(changed),previous_length=previous,
            meaning='Apply parent then these exact logical-row replacements; truncate to length. Physical page map is in the case metadata.')
        path=directory/(label+'_state.json');self.budget.json(path,value)
        ref=dict(path=str(path.resolve()),sha256=digest(path));old.update(length=n,parent=ref)
        return ref
    def close(self):
        for old in self.previous.values():
            old['mm'].flush();del old['mm'];old['path'].unlink(missing_ok=True)
        self.previous.clear();self.budget.used-=self.scratch_bytes;self.scratch_bytes=0


def reconstruct(ref,out):
    """Restore any immutable state chain without the producer or mutable scratch."""
    chain=[];current=ref
    while current is not None:
        path=Path(current['path'])
        if digest(path)!=current['sha256']:raise ValueError('Changed KV state manifest')
        value=json.loads(path.read_text());chain.append(value);current=value['parent']
    latest=chain[0];shape=latest['shape'];capacity=max(v['length'] for v in chain)
    data=np.lib.format.open_memmap(out,mode='w+',dtype=np.uint16,shape=(capacity,*shape[1:]))
    for value in reversed(chain):
        for part in value['parts']:
            if digest(part['path'])!=part['sha256']:raise ValueError('Changed KV journal patch')
            with np.load(part['path']) as a:data[a['indices']]=a['values']
    data.flush();return data[:latest['length']]


def validate_refs(refs,seen=None):
    seen=set() if seen is None else seen
    for current in refs:
        while current is not None and current['path'] not in seen:
            if digest(current['path'])!=current['sha256']:raise ValueError('Changed KV state checkpoint')
            value=json.loads(Path(current['path']).read_text());seen.add(current['path'])
            for part in value['parts']:
                if digest(part['path'])!=part['sha256']:raise ValueError('Changed KV checkpoint patch')
            current=value['parent']
    return seen
