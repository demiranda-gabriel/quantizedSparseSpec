"""New bootstrap experiment using a checked private copy of the frozen r3 driver."""
from pathlib import Path
import sys
from types import FunctionType
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import pillar_verify_worker as frozen
from qspec_archive.bootstrap_factors import adapted_execute


def main():
    run=frozen.run
    private=FunctionType(run.__code__,dict(run.__globals__,execute_groups=adapted_execute(frozen.execute_groups)),
        run.__name__,run.__defaults__,run.__closure__)
    frozen.run=private
    try:frozen.main()
    finally:frozen.run=run


if __name__=='__main__':main()
