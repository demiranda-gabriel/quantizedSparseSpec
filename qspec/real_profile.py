"""Optional diagnostic spans. CUDA spans are stream intervals, not kernel-only time.

Host spans are inclusive and may nest; process time is CPU consumption, wall time
includes waits. Never add CUDA spans to host wall time or sum nested scopes.
No CUDA events or clock reads are made when profiling is disabled.
"""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
import time
import torch


class ComponentProfile:
    def __init__(self, enabled=False):
        self.enabled=enabled;self.current=None;self.pending=[];self.outside={}

    def begin(self):
        if self.enabled:
            self.flush();self.current={}

    def end(self, row):
        if self.enabled:
            row['components']=self.current;self.current=None

    def scope(self, name, *, gpu=False):
        if not self.enabled:return nullcontext()
        return self._scope(name,gpu)

    @contextmanager
    def _scope(self, name, gpu):
        dest=self.current if self.current is not None else self.outside
        metrics=dest.setdefault(name,dict(calls=0,host_wall_seconds=0.,cpu_process_seconds=0.,cuda_stream_seconds=0.))
        if gpu:
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record()
        wall=time.perf_counter();cpu=time.process_time()
        try:yield
        finally:
            metrics['calls']+=1
            metrics['host_wall_seconds']+=time.perf_counter()-wall
            metrics['cpu_process_seconds']+=time.process_time()-cpu
            if gpu:
                end.record();self.pending.append((start,end,metrics))

    def call(self, name, fn, *args, gpu=False, **kwargs):
        if not self.enabled:return fn(*args,**kwargs)
        with self._scope(name,gpu):return fn(*args,**kwargs)

    def flush(self, *, force=False):
        if not self.enabled:return
        # Bound event memory even during long prefills. This synchronization is
        # diagnostic overhead, one reason profiled runs cannot supply poster TPS.
        if force or len(self.pending)>4096:
            torch.cuda.synchronize();force=True
        pending=[]
        for start,end,metrics in self.pending:
            if force or end.query():metrics['cuda_stream_seconds']+=start.elapsed_time(end)/1000.
            else:pending.append((start,end,metrics))
        self.pending=pending

    def summary(self):
        self.flush(force=True)
        return dict(enabled=self.enabled,outside_iteration=self.outside,
            interpretation='Inclusive nested CPU wall/process scopes and CUDA stream intervals; CUDA intervals may include host enqueue gaps. Do not add CPU and CUDA times or nested scopes. Profile runs are diagnostic, not throughput evidence.')
