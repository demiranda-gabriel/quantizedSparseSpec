#!/bin/bash
# Rebuild the poster PDF.
#   ./build.sh            compile poster.tex -> poster.pdf (after editing poster.tex or sections/*.tex)
#   ./build.sh figures    first rebuild every figure from experiments/poster/data/, then compile
#   ./build.sh fig_accept,fig_accuracy     rebuild only these figures, then compile
# Needs tectonic (https://tectonic-typesetting.github.io) for the PDF, and uv for the figures.
set -u
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); cd "$HERE" || exit 1
if [ $# -ge 1 ]; then
  ONLY=""; [ "$1" != "figures" ] && ONLY="--only $1"
  OMP_NUM_THREADS=1 uv run --no-project --with matplotlib --with numpy python make_figures.py $ONLY || { echo "FIGURES FAILED"; exit 1; }
fi
LOG=$(mktemp)
if ! tectonic --print poster.tex > "$LOG" 2>&1; then
  echo "COMPILE FAILED:"; grep -E -A3 '^error|^!' "$LOG"; echo "full log: $LOG"; exit 1
fi
if grep -q '^Overfull \\vbox' "$LOG"; then
  echo "WARNING: a column is taller than the page:"; grep '^Overfull \\vbox' "$LOG" | sort -u
else
  echo "no overflow"
fi
rm -f "$LOG"
echo "wrote $HERE/poster.pdf"
