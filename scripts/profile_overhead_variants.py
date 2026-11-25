"""Profile original, fold-only, and combined B8 W4 loops sequentially on one GPU."""
import argparse
from pathlib import Path
import sys
import benchmark_real_8b


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for name, flags in [('original', []), ('fold_only', ['--fold-stall']),
                        ('combined', ['--stage-rows', '--fold-stall', '--parallel-cdf'])]:
        root = args.out/name
        sys.argv = ['benchmark_real_8b.py', '--batches', '8', '--arms', 'w4_sparse',
                    '--diagnostic-cap', '128', '--timing-only', '--profile-components',
                    '--arm-seconds', '300', '--max-seconds', '900', '--out', str(root), *flags]
        benchmark_real_8b.main()
        if not (root/'DONE').exists():
            raise RuntimeError(f'Incomplete diagnostic unit: {root}')
