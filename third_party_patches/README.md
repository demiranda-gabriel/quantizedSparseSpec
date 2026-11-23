The P2 capacity diff targets pinned SparseSpec5c9616c. It changes only the total flattened draft
indices and verification-score capacities, from128k/256k to512k/512k. The upstream checkout is
left untouched: benchmark_native_scaling_worker.py applies the equivalent two class-constant
assignments before native metadata, generated code or CUDA graphs are initialized. The frozen
plan hashes the diff and all relevant source files and records both capacities.

The diff is a zero-context patch; check it from the SparseSpec checkout with:

```sh
git apply --check --unidiff-zero ../../third_party_patches/sparsespec_pillar_capacity_512k.patch
```

Do not apply it to the shared checkout during a run. A separate first worker runs upstream BF16
attention and score reference checks at every planned verification query stride (k+1), plus exact
TopK near the end of the expanded score extent. GPU validation is pending until that worker passes.
This is a capacity variant, not a new attention algorithm or a native model correctness PASS.
