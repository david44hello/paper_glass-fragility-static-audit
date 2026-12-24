#!/usr/bin/env bash
# Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0; see LICENSE.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

if [[ ${1:-} == --test ]]; then
    exec python3 -B scripts/audit.py --test
fi

for file in lean-toolchain lakefile.toml lake-manifest.json GlassSpectra.lean CLAIM_MAP.tsv; do
    if [[ ! -s "$file" ]]; then
        echo "Missing or empty release input: $file" >&2
        exit 1
    fi
done

if [[ ! -s FROZEN_STATEMENTS_SHA256SUMS ]]; then
    echo "Missing or empty release input: FROZEN_STATEMENTS_SHA256SUMS" >&2
    exit 1
fi
(cd .. && sha256sum -c lean/FROZEN_STATEMENTS_SHA256SUMS)

python3 -B scripts/audit.py --scan

if [[ ! -f .lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean ]]; then
    if [[ -L .lake/packages || -L .lake/packages/mathlib ]]; then
        echo 'The linked package cache is missing Mathlib.olean.' >&2
        exit 1
    fi
    lake exe cache get
fi
lake --no-cache build
python3 -B scripts/audit.py
echo 'PASS Build, source scan and mapped declaration audit.'
