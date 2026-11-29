"""P7-ref engine launcher (hf environment on a GPU worker): starts the SparseSpec-environment child with the upstream tree."""
from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qspec.generation import PROJECT
from qspec.sparsespec_build import assert_compute_node, build_environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hf', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--timeout', type=int, default=5400)
    a, rest = p.parse_known_args(); assert_compute_node()
    out = (PROJECT / a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    env = build_environment(PROJECT, PROJECT / 'build_cache/sparsespec/native')
    # The fork is put first on the path so the run does not depend on which FlashInfer is installed in the shared environment.
    env['PYTHONPATH'] = os.pathsep.join([str(PROJECT / 'code/third_party/flashinfer-ai'), str(CODE), str(PROJECT / 'code/third_party/SparseSpec')])
    env.update(LOCAL_RANK='0', LOCAL_WORLD_SIZE='1', PYTHONOPTIMIZE='0', CUDA_LAUNCH_BLOCKING='0')
    python = PROJECT / 'code/envs/sparsespec/.venv/bin/python'
    with (out / 'worker.log').open('a') as log:
        subprocess.run([str(python), str(CODE / 'scripts/p7_ref_engine_worker.py'), '--hf', str((PROJECT / a.hf).resolve()), '--out', str(out), *rest],
                       env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=a.timeout)


if __name__ == '__main__':
    main()
