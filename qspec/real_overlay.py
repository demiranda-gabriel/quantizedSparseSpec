"""Isolated real-run overlay: same checked implementation diff, no owner restoration.

GNU patch tries fchown on Lustre in the managed Codex sandbox and gets EINVAL.
git apply validates/applies the exact same diff without restoring foreign owners.
The frozen synthetic overlay builder and submitted GPU producers stay unchanged.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from .w4_overlay import digest,implementation_patch


def materialize_real_overlay(project,out):
    project=Path(project);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    patch_path=project/'code/third_party_patches/sparsespec_aligned_w4_impl.patch';text=implementation_patch(project)
    if patch_path.read_text()!=text:raise ValueError('Canonical implementation differs from checked patch')
    base=project/'code/third_party/SparseSpec';root=out/'source_overlay'
    source={str(p.relative_to(base)):digest(p) for p in sorted((base/'serve').rglob('*'))
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    identity=dict(patch_sha256=digest(patch_path),source_files=source,application='git apply; content only')
    if root.exists():
        saved=json.loads((root/'overlay_manifest.json').read_text())
        if saved['identity']!=identity:raise ValueError('Real overlay identity changed')
        for name,sha in saved['overlay_files'].items():
            if digest(root/name)!=sha:raise ValueError('Real overlay file changed:'+name)
        return root,saved
    temporary=Path(tempfile.mkdtemp(prefix='.real_overlay_',dir=out))
    try:
        shutil.copytree(base/'serve',temporary/'serve',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        os.symlink(base/'3rdparty',temporary/'3rdparty',target_is_directory=True)
        subprocess.run(['git','apply','--unidiff-zero','--unsafe-paths','--directory',str(temporary)],input=text,text=True,check=True,capture_output=True)
        if (temporary/'serve/model/w4_draft.py').read_text()!=(project/'code/qspec/w4_draft.py').read_text():raise ValueError('Real overlay module differs')
        files={str(p.relative_to(temporary)):digest(p) for p in sorted((temporary/'serve').rglob('*')) if p.is_file()}
        saved=dict(identity=identity,overlay_files=files)
        (temporary/'overlay_manifest.json').write_text(json.dumps(saved,indent=2)+'\n');os.replace(temporary,root)
        return root,saved
    finally:
        if temporary.exists():shutil.rmtree(temporary)
