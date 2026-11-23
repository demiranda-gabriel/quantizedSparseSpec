"""Build a checked P2.7 implementation patch and isolated source overlay; no upstream writes."""
from __future__ import annotations
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation_patch(project):
    project=Path(project);base=project/'code/third_party/SparseSpec';patch=[]
    name='serve/model/w4_draft.py';new=(project/'code/qspec/w4_draft.py').read_text();compile(new,name,'exec')
    patch.extend(difflib.unified_diff([],new.splitlines(True),fromfile='/dev/null',tofile='b/'+name,n=0))
    name='serve/run.py';old=(base/name).read_text()
    needle='    enable_wandb: bool = False,\n'
    assert old.count(needle)==1
    new=old.replace(needle,'''    draft_weight_manifest: str | None = None,
    draft_weight_mode: str = "w4",
    draft_reserve_bytes: int = 4 * 1024**3,
'''+needle,1)
    needle='    model_size = model_config.element_size() * dtype_to_bytes(default_dtype)\n'
    assert new.count(needle)==1
    new=new.replace(needle,needle+'''    w4_budget = None
    if draft_weight_manifest is not None:
        if tp_ranks != 1 or batch_policy != "naive" or not cuda_graph:
            raise ValueError("Aligned weight prototype requires TP1/naive/graphs")
        expected_cache = "full" if draft_weight_mode == "bf16_full" else "pillar"
        if kv_cache != expected_cache:
            raise ValueError("Weight arm and attention cache mode disagree")
        from serve.model.w4_draft import reserve_w4_resources
        w4_budget = reserve_w4_resources(
            draft_weight_manifest, model_config, max_batch_size, spec_stride,
            mode=draft_weight_mode, reserve_bytes=draft_reserve_bytes,
        )
        model_size = w4_budget.reserved_model_bytes
''',1)
    needle='''                model = CUDAGraphModelWrapper(model)
                if cuda_graph:
'''
    assert new.count(needle)==1
    new=new.replace(needle,'''                if w4_budget is not None:
                    from serve.model.w4_draft import make_aligned_w4_dispatcher
                    model = make_aligned_w4_dispatcher(
                        model, kv_pool, w4_budget, cuda_graph,
                        prefill_query_cap=max_batch_size * chunk_size,
                    )
                else:
                    model = CUDAGraphModelWrapper(model)
                if cuda_graph and w4_budget is None:
''',1)
    compile(new,name,'exec');patch.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+name,tofile='b/'+name,n=0))
    name='serve/scheduler/scheduler.py';old=(base/name).read_text()
    needle='                self.model.register_input(**input_metadata_tensors)\n'
    assert old.count(needle)==1
    new=old.replace(needle,'''                if hasattr(self.model, "set_request_roles"):
                    self.model.set_request_roles([r.status for r in self.active_requests])
'''+needle,1)
    compile(new,name,'exec');patch.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+name,tofile='b/'+name,n=0))
    return ''.join(patch)


def materialize_overlay(project,out):
    project=Path(project);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    patch_path=project/'code/third_party_patches/sparsespec_aligned_w4_impl.patch'
    text=implementation_patch(project)
    if patch_path.read_text()!=text:raise ValueError('Implementation patch differs from CPU-tested canonical module')
    root=out/'source_overlay';base=project/'code/third_party/SparseSpec'
    source={str(p.relative_to(base)):digest(p) for p in sorted((base/'serve').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    identity=dict(patch_sha256=digest(patch_path),source_files=source)
    if root.exists():
        saved=json.loads((root/'overlay_manifest.json').read_text())
        if saved['identity']!=identity:raise ValueError('Overlay source identity changed')
        for name,sha in saved['overlay_files'].items():
            if digest(root/name)!=sha:raise ValueError(f'Patched overlay changed:{name}')
        return root,saved
    temporary=Path(tempfile.mkdtemp(prefix='.w4_overlay_',dir=out))
    try:
        shutil.copytree(base/'serve',temporary/'serve',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        os.symlink(base/'3rdparty',temporary/'3rdparty',target_is_directory=True)
        subprocess.run(['patch','--batch','-p1','-d',str(temporary)],input=text,text=True,check=True,capture_output=True)
        if (temporary/'serve/model/w4_draft.py').read_text()!=(project/'code/qspec/w4_draft.py').read_text():raise ValueError('Overlay module mismatch')
        files={str(p.relative_to(temporary)):digest(p) for p in sorted((temporary/'serve').rglob('*')) if p.is_file()}
        saved=dict(identity=identity,overlay_files=files)
        (temporary/'overlay_manifest.json').write_text(json.dumps(saved,indent=2)+'\n')
        os.replace(temporary,root)
        return root,saved
    finally:
        if temporary.exists():shutil.rmtree(temporary)
