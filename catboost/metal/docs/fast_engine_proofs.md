# Proofs about the fast engine

`proofs/prove_fast_engine.py` states properties of the fast engine's integer arithmetic,
indexing and buffer use, and has the [Z3](https://github.com/Z3Prover/z3) solver show that no
input violates them:

    pip install z3-solver
    python catboost/metal/proofs/prove_fast_engine.py --self-test

It takes about a second, and `tests/test_fast_engine_proofs.py` runs it with the test suite.

| Property | For all |
| --- | --- |
| A histogram cell of a tile cannot overflow its 32-bit counter | data, row orders |
| Rounded gradients and weights stay within 2^17, floating-point error included | gradients, weights, rounding draws |
| The integer steps of the score noise equal CUDA's | 2^64 seeds |
| Packed feature values read back unchanged, on the host and the GPU, and never disturb another column | words, columns, values at 1, 4 and 8 bits |
| Counting 4-bit features in pairs gives each feature the sums it would get alone | words, features, bins |
| The loop over the set bits of a one-bit word visits each exactly once and ends | words |
| Histogram writes are in bounds, and no two threads or groups write the same cell | features, bins, slots |
| Tiles cover every row of a leaf exactly once and always fit the job and scratch tables | leaf sizes below 2^31 rows |
| The smaller child is counted, and both children end in the right slots | leaf sizes, sums |
| CTR state codes are distinct below 255 rows, and in range above | counts |
| Work that may overlap on the GPU writes only buffers of its own feature block | the kernels and their bindings |

## How far to trust them

The solver reasons about models of the code, written by hand in the script, not about the
compiled program. Two things keep the models honest:

- Each proof quotes the source lines it models, and fails when one of them changes. A proof
  that fails this way means "look at the model again", not "there is a bug".
- `--self-test` breaks every model the way a bug would (a wrong stride, a missing term,
  a tile twice as large) and requires a concrete counterexample.

Not proved:

- Floating-point scoring: sums over tiles and leaves, sibling subtraction and scores are float32 with
  compensated summation, so they are accurate, not exact. The sibling proof is about exact sums.
- That a row belongs to the right leaf, that the split search picks the right candidate, and
  that the trained model is as good as CUDA's. Tests and comparisons with CUDA cover these.
- The normal distribution made from the noise generator's integers: CUDA computes it in float32,
  this engine in float64.
- The Metal compiler, driver and hardware, the general engine, and the pairwise objectives.
- That buffers returned to the pool are no longer in use; the code waits for pending work first.
