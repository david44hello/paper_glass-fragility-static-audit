# Kernel axiom audit

Lean reported dependencies for 20 distinct declarations in 20 mapped rows of CLAIM_MAP.tsv. Rows without a declaration: 0.

The permitted kernel axioms are `propext`, `Classical.choice` and `Quot.sound`. CLAIM_MAP.tsv describes the scope of each statement.

| Lean declaration | CLAIM_MAP.tsv lines | Kernel axioms |
| --- | --- | --- |
| `GlassSpectra.hessian_symm` | 18 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_1_anisotropic` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_1_gruneisen` | 3 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_1_scale_invariance` | 2 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_1_soft_mode` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_1_trimming` | 6 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_2_born_huang` | 10 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_2_drift` | 13 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_2_drift_degenerate` | 14 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_2_nonaffine_sum` | 12 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_2_shoving` | 9 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_2_two_point` | 8 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_2_width` | 7 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_4_isotropic` | 15 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_4_pair` | 16 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.lemma_2_4_volume` | 17 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.pairModel_exists` | 21 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.pseudoinverse_penrose` | 19 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.relaxed_response` | 11 | `Classical.choice`, `Quot.sound`, `propext` |
| `GlassSpectra.stableMinimum_exists` | 20 | `Classical.choice`, `Quot.sound`, `propext` |
