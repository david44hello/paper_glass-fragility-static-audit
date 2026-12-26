# Cryptographic Timestamp Proof — paper_glass-fragility-static-audit (v3)

This document certifies the exact cryptographic SHA-256 fingerprint(s) of the artifact(s) listed below
at the stated UTC time(s), using zero-trust, independently verifiable third-party timestamping protocols.
Only 32-byte SHA-256 hashes left the author's workstation to obtain these proofs.

## Timestamp Status at a Glance
- **Certified Artifact / Version:** `paper_glass-fragility-static-audit (v3)`
- **Proof Package Generated:** `2026-12-26 00:35:33 UTC`
- **Manifest (`SHA256SUMS.txt`) SHA-256:** `8e94fbff3ca953ca72df8ae23a9bfca51d6b48e971d5cc0db540c0aa58709811`
- **RFC 3161 Trusted Timestamp (Instant UTC):** **VERIFIED — 2026-12-26 00:35:27 UTC** (signed by DigiCert, serial `0xE9DC08F7AA2C2569B97D2C35A361EE6D`; verified locally with OpenSSL against system CA root bundle)
- **OpenTimestamps (Bitcoin Blockchain):** **Pending Bitcoin confirmation — submitted 2026-12-26 00:35 UTC** (3 public Bitcoin calendar(s) committed; Bitcoin block inclusion typically completes in 1–2 hours; not yet Bitcoin-confirmed)

## Certified Files & Exact SHA-256 Fingerprints
| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `glass_fragility_static_audit_v3.pdf` | 904,068 | `b2d896f059a90a9c7349d6392007cc31a1f5e4fc258855519bc76d76d6d240d8` |
| `glass_fragility_static_audit_v3.tex` | 139,698 | `71568174e0fd8d1c9c476e6d5fc67c75c2a21a5b06dbaa7908b3d9de5f533fd1` |
| `glass_fragility_static_audit_v3_source.zip` | 217,572 | `a16ae9806ef502d4f74043aba96acc2bbc1d10aeacfe62198cfcaba679f26094` |

## Cryptographic Proof Files in This Folder
- **RFC 3161 (`.tsr`):** `SHA256SUMS.txt.tsr` certifies `SHA256SUMS.txt` (SHA-256 `8e94fbff3ca953ca72df8ae23a9bfca51d6b48e971d5cc0db540c0aa58709811`) at **`2026-12-26 00:35:27 UTC`** via DigiCert (`http://timestamp.digicert.com`), status: **VERIFIED**.
- **RFC 3161 (`.tsr`):** `glass_fragility_static_audit_v3.pdf.tsr` certifies `glass_fragility_static_audit_v3.pdf` (SHA-256 `b2d896f059a90a9c7349d6392007cc31a1f5e4fc258855519bc76d76d6d240d8`) at **`2026-12-26 00:35:27 UTC`** via DigiCert (`http://timestamp.digicert.com`), status: **VERIFIED**.
- **OpenTimestamps (`.ots`):** `SHA256SUMS.txt.ots` certifies `SHA256SUMS.txt` (SHA-256 `8e94fbff3ca953ca72df8ae23a9bfca51d6b48e971d5cc0db540c0aa58709811`) — **Pending Bitcoin confirmation — submitted 2026-12-26 00:35 UTC** (calendars: `https://alice.btc.calendar.opentimestamps.org`, `https://btc.calendar.catallaxy.com`, `https://finney.calendar.eternitywall.com`).
- **OpenTimestamps (`.ots`):** `glass_fragility_static_audit_v3.pdf.ots` certifies `glass_fragility_static_audit_v3.pdf` (SHA-256 `b2d896f059a90a9c7349d6392007cc31a1f5e4fc258855519bc76d76d6d240d8`) — **Pending Bitcoin confirmation — submitted 2026-12-26 00:35 UTC** (calendars: `https://alice.btc.calendar.opentimestamps.org`, `https://btc.calendar.catallaxy.com`, `https://finney.calendar.eternitywall.com`).

## Public Links & Third-Party Web Archives
- **Zenodo:** https://doi.org/10.5281/zenodo.25643344
- **GitHub:** https://github.com/david44hello/paper_glass-fragility-static-audit/tree/v3
- **Wayback Machine** (`https://doi.org/10.5281/zenodo.25643344`): `unavailable` (Best-effort ping did not complete within 6s (TimeoutError: The read operation timed out))
- **Wayback Machine** (`https://github.com/david44hello/paper_glass-fragility-static-audit/tree/v3`): `unavailable` (Best-effort ping did not complete within 6s (TimeoutError: The read operation timed out))
- **Software Heritage** (`https://github.com/david44hello/paper_glass-fragility-static-audit`): `accepted` -> https://archive.softwareheritage.org/browse/origin/directory/?origin_url=https%3A%2F%2Fgithub.com%2Fdavid44hello%2Fpaper_glass-fragility-static-audit (Save request status: accepted)

## How Anyone Can Independently Verify This Proof

1. **Check that the artifact files match the signed manifest:**
   ```bash
   sha256sum -c SHA256SUMS.txt
   ```
2. **Verify the OpenTimestamps Bitcoin proof (no installation required):**
   - Drag and drop `SHA256SUMS.txt` and `SHA256SUMS.txt.ots` onto **https://opentimestamps.org**
   - Or drag and drop `glass_fragility_static_audit_v3.pdf` and `glass_fragility_static_audit_v3.pdf.ots` directly onto **https://opentimestamps.org**
   - Or from the command line (`opentimestamps-client`):
     ```bash
     ots verify SHA256SUMS.txt.ots
     ```
3. **Verify the instant RFC 3161 UTC timestamp with standard OpenSSL:**
   ```bash
   openssl ts -verify -in SHA256SUMS.txt.tsr -data SHA256SUMS.txt -CAfile /etc/ssl/certs/ca-certificates.crt
   openssl ts -reply -in SHA256SUMS.txt.tsr -text
   ```
