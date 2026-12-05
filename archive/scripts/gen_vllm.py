"""A1 vLLM generation. See docs/generation.md for the pilot and resume contract."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qspec.generation import main


if __name__ == "__main__":
    main("vllm")
