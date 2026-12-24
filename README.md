# Zero-Temperature Atomic Structure and Vibrations Fail to Predict Glass Fragility Across Chemistries

**Author:** Dave Goel (ORCID: [0009-0008-7568-1943](https://orcid.org/0009-0008-7568-1943))  
**Version:** `v1` (December 20, 2026 UTC)  
**Zenodo `v1` DOI:** [10.5281/zenodo.25434563](https://doi.org/10.5281/zenodo.25434563)  
**Latest version DOI:** [10.5281/zenodo.25434562](https://doi.org/10.5281/zenodo.25434562)  
**Rights:** All rights reserved.

## Summary

This repository hosts the `v1` preprint, LaTeX source, vector figures, and complete 167-check offline replay archive for *Zero-Temperature Atomic Structure and Vibrations Fail to Predict Glass Fragility Across Chemistries*.

Across a uniform, replayable 47-material inorganic and metallic glass benchmark spanning 6 bonding classes (235 archived `MACE-MP-0` structures and Hessian spectra plus 14 tightly converged `float64` numerical minima), zero-temperature local structural and Hessian-spectral descriptors do **not** establish a cross-chemistry predictor of glass fragility:

- Material-level `Ψ ≡ R_λ^(H) · σ̄_θ^(local) / Z_bond` carries near-zero within-class correlation (`r_within = +0.010`) and is outperformed by a bonding-class descriptor-median reference model (`r(log m) = +0.728`, MRE = 16.3% vs. +0.607, 17.4%).
- Under descriptive six-class cluster resampling (B = 5,000), every comparison crosses zero (including the spectral increment over pure geometry, all-47 gaps over matched one-parameter K/G and ν, and error reduction below the 25.0% constant-median baseline).
- Ψ exhibits cutoff sensitivity (16.5%–24.5% MRE), opposite endpoint biases on covalent oxides (+57.1%) and metavalent phase-change alloys (−30.4%), and degradation under source-traced alternative fragility labels.
- Numerical-convergence (`float64` re-minimization on 14 spanning glasses: ρ = +0.996, r = +0.993) and cross-potential (`MatterSim-v1`, `Orb-v3-Cons`, `CHGNet v0.3.0`) audits isolate this predictive failure from force-field drift (which reaches +81% in raw affine shear stiffness `G_aff`) and direct-force Jacobian curl (`Orb-v3-Direct`: 39.3% median complex modes).

## Repository Layout

- `paper/glass_fragility_static_audit_v1.pdf` — Frozen `v1` preprint (24 pages; MD5 `d496c3a4eb4fd0f5ee8c51cd60f3ee6d`).
- `paper/glass_fragility_static_audit_v1.tex` — Public LaTeX source for the `v1` preprint (MD5 `d7fedfdce18840ae8cf51fbde172ca94`).
- `paper/figures/fig1..fig4.pdf` — Publication vector figures.
- `archive/` — Full offline replay archive (235 atomic structures and Hessian spectra, 14 `float64` tight minima, cross-uMLIP and finite-T datasets, upstream simulation scripts, and `SHA256SUMS`).

- `lean/` — Lean 4 proofs of the three lemmas of Section 2.2 (Lemmas 2.1, 2.2 and 2.4). No result from the literature is assumed. The simulations, data and statistics of the paper are not formalized. Start with [lean/README.md](lean/README.md).

## Offline Verification (`167/167` Checks)

```bash
cd archive
sha256sum -c SHA256SUMS
python3 -O scripts/replay_all_tables_and_stats.py --test
python3 scripts/generate_figures.py --test --out-dir /tmp/fig_check
```

## Rights

Copyright © 2026 Dave Goel. All rights reserved, except for the Lean formalization in `lean/`, which is licensed under the Apache License 2.0; see [LICENSE](LICENSE), [LICENSE-APACHE](LICENSE-APACHE) and [NOTICE](NOTICE).
