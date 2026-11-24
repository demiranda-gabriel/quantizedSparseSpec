"""Private selection variants; original producer functions/globals stay untouched."""
from __future__ import annotations
import inspect
import textwrap
from types import FunctionType
from .real_selection import selection_rows,SafeSelectionDispatcher


def cheaper_selection_rows():
    source=textwrap.dedent(inspect.getsource(selection_rows))
    heavy=("        pages=list(host[start:start+n]);live_pages=list(live.indices[:n])\n"
           "        require(pages==live_pages,'Selection physical pages differ from live request prefix')\n"
           "        require(all(0<=int(p)<pool.capacity for p in pages),'Selection physical KV page outside pool')\n")
    if source.count(heavy)!=1:raise ValueError('Cheap selection patch no longer matches')
    ns={};exec(compile(source.replace(heavy,''),'<timing-only selection rows>','exec'),selection_rows.__globals__,ns)
    return ns['selection_rows']


CHEAP_ROWS=cheaper_selection_rows()


class _TopK:
    def __init__(self,inner,prof):self.inner=inner;self.prof=prof
    def run(self,**kwargs):return self.prof.call('selection_topk',self.inner.run,gpu=True,**kwargs)


class _Kernel:
    def __init__(self,inner,prof):self.inner=inner;self.prof=prof
    def __getitem__(self,grid):
        return lambda *args:self.prof.call('selection_index_write',self.inner[grid],*args,gpu=True)


class _Cache:
    def __init__(self,inner,prof):self.inner=inner;self.prof=prof
    def __getattr__(self,name):
        value=getattr(self.inner,name)
        if name=='update_selected_indices_kernel':return _Kernel(value,self.prof)
        return value


class ModeSelectionDispatcher(SafeSelectionDispatcher):
    def __init__(self,native,scheduler,observer,*,timing_only,prof):
        super().__init__(_Cache(native,prof) if prof.enabled else native,scheduler,observer)
        self.prof=prof
        rows=CHEAP_ROWS if timing_only else selection_rows
        def checked(*args,**kwargs):return prof.call('selection_guards',rows,*args,**kwargs)
        method=SafeSelectionDispatcher.dispatch_update_selected_indices
        namespace=dict(method.__globals__,selection_rows=checked)
        self._dispatch=FunctionType(method.__code__,namespace,method.__name__,method.__defaults__,method.__closure__)

    def dispatch_update_selected_indices(self,**kwargs):
        if self.prof.enabled and len(kwargs['wrappers'])==2:
            kwargs=dict(kwargs,wrappers=[kwargs['wrappers'][0],_TopK(kwargs['wrappers'][1],self.prof)])
        return self.prof.call('selection_total',self._dispatch,self,**kwargs)
