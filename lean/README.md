<!-- LIVE-LINKS-START -->
**Checked by two separate proof checkers: Lean 4 and nanoda. Statements compared with Comparator.**

The formalized main theorems are proved using only Lean's three standard axioms, with no external results assumed (scope exceptions listed below).

| Check | What it tells the reader | Result |
|---|---|---|
| Lean 4 | every step of the proofs is correct | passed |
| nanoda | a second proof checker, written independently, agrees with Lean | passed |
| Comparator | the theorems that are proved are exactly the ones we state | passed |

Blog & proof news: https://mathpreprints.org/u/davegoel/lean/repo/paper_glass-fragility-static-audit/
<!-- LIVE-LINKS-END -->

# Zero-temperature atomic structure and vibrations fail to predict glass fragility across chemistries: Lean 4 proofs

The paper's link is on the [front page of this repository](https://github.com/david44hello/paper_glass-fragility-static-audit).

This folder proves Lemmas 2.1, 2.2 and 2.4 of the paper in Lean 4, subject to the following scope limits: Lemma 2.1 covers the fixed-branch median estimator using fixed-vector curvatures or ordered eigenvalues (not arbitrary finite-strain estimators), with orthonormal modes for the compliance calculation; the pair-potential result in Lemma 2.4 covers finite sums over nonzero bonds with each potential twice continuously differentiable at its bond length. The Hessian, the affine elastic constants and the non-affine force are second derivatives of an energy that depends on the atoms and on the deformation of the cell. The descriptors are functions of the ordered eigenvalues of this Hessian and, for the local compliance, of its eigenvectors.

No result of other authors is assumed. The derivative of eigenvalue sums with degenerate levels, the bounds of Kantorovich and Popoviciu, and the formula of Maloney and Lemaître for the elastic response of relaxed atoms are proved here.

[WHAT_TO_READ.md](WHAT_TO_READ.md) explains the statements, the conditions, and what is not formalized.

`Challenge.lean` is the one file with open proofs. It states the 20 compared theorems, with all definitions, for an independent check with `lake comparator`.

## How to verify

Install `elan`. It reads the Lean version from `lean-toolchain`. Then run in this folder:

```bash
bash scripts/check.sh
```

The script fetches the compiled Mathlib library, builds every proof, checks the hashes of the statement files, and compares the axioms that Lean reports with [AUDIT.md](AUDIT.md).

Expected final lines:

```text
Audited 20 distinct declarations across 20 mapped rows (0 unmapped).
PASS AUDIT.md matches the permitted axiom reports.
PASS Build, source scan and mapped declaration audit.
```

To compare the statements with the library, run in the same folder:

```bash
export PATH="$(lean --print-prefix)/bin:$PATH"
lake comparator --config comparator.json
```

It checks that the library proves exactly the statements of `Challenge.lean` from the three standard axioms. It ends with `Your solution is okay!`.

Every statement uses only Lean's three standard axioms `propext`, `Classical.choice` and `Quot.sound`. To print them for the 20 statements, run `lake env lean PrintAxioms.lean`.

Copyright (C) Dave Goel 2026–now. Licensed under the Apache License 2.0; see LICENSE.
