# Inputs of the 4-bit kernel proof for Qwen3-8B

`scripts/check_marlin_draft_v4.py` compares the 4-bit kernel with a 32-bit reference instead of the usual
16-bit one. Before it runs for Qwen3-8B it requires the evidence for that choice
(`qspec/marlin_reference_v4.py`): two diagnostic probes showing that the kernel matches a 32-bit reference
while a 16-bit reference of the same product does not, and the logs of the two earlier proof attempts that
failed for this reason. These are the four files, from our development runs, with the absolute paths of our
cluster replaced by `<project>`.

Copy them into the project directory before producing the proofs:

```sh
cp -r code/experiments/poster/data/proof_prerequisites/results .
```

The probes were written by `archive/scripts/diagnose_marlin_reference.py`.
