# Cryptographic Timestamp Proof — paper_glass-fragility-static-audit (v2)

This document certifies the exact cryptographic SHA-256 fingerprint(s) of the artifact(s) listed below
at the stated UTC time(s), using zero-trust, independently verifiable third-party timestamping protocols.
Only 32-byte SHA-256 hashes left the author's workstation to obtain these proofs.

## Timestamp Status at a Glance
- **Certified Artifact / Version:** `paper_glass-fragility-static-audit (v2)`
- **Proof Package Generated:** `2026-12-24 05:30:26 UTC`
- **Manifest (`SHA256SUMS.txt`) SHA-256:** `12966aa76fd0ba9e7dc7a0bf0c31508a992deab4d8d75bc45f69fae500e9f779`
- **RFC 3161 Trusted Timestamp (Instant UTC):** **VERIFIED — 2026-12-24 05:30:19 UTC** (signed by DigiCert, serial `0x3A463E0E1A4A2B71C9A4C80AA15444C1`; verified locally with OpenSSL against system CA root bundle)
- **OpenTimestamps (Bitcoin Blockchain):** **Pending Bitcoin confirmation — submitted 2026-12-24 05:30 UTC** (4 public Bitcoin calendar(s) committed; Bitcoin block inclusion typically completes in 1–2 hours; not yet Bitcoin-confirmed)

## Certified Files & Exact SHA-256 Fingerprints
| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `glass_fragility_static_audit_v2.pdf` | 928,264 | `fa64a2379c82a8aab1bd860d0b01d62f5f389a8b2e9484ba62b3a4a0f11b589c` |
| `glass_fragility_static_audit_v2.tex` | 137,822 | `d5f458957758caa72e8ba7200d2f3cfea6c7fdc4066f20fc3c14b4372cb09cb8` |
| `glass_fragility_static_audit_v2_source.zip` | 217,137 | `3c6b437110891fc80aff1c4c465c1a9707e53b6b244026d1eb987fe5f1bfae4d` |

## Cryptographic Proof Files in This Folder
- **RFC 3161 (`.tsr`):** `SHA256SUMS.txt.tsr` certifies `SHA256SUMS.txt` (SHA-256 `12966aa76fd0ba9e7dc7a0bf0c31508a992deab4d8d75bc45f69fae500e9f779`) at **`2026-12-24 05:30:19 UTC`** via DigiCert (`http://timestamp.digicert.com`), status: **VERIFIED**.
- **RFC 3161 (`.tsr`):** `glass_fragility_static_audit_v2.pdf.tsr` certifies `glass_fragility_static_audit_v2.pdf` (SHA-256 `fa64a2379c82a8aab1bd860d0b01d62f5f389a8b2e9484ba62b3a4a0f11b589c`) at **`2026-12-24 05:30:19 UTC`** via DigiCert (`http://timestamp.digicert.com`), status: **VERIFIED**.
- **OpenTimestamps (`.ots`):** `SHA256SUMS.txt.ots` certifies `SHA256SUMS.txt` (SHA-256 `12966aa76fd0ba9e7dc7a0bf0c31508a992deab4d8d75bc45f69fae500e9f779`) — **Pending Bitcoin confirmation — submitted 2026-12-24 05:30 UTC** (calendars: `https://alice.btc.calendar.opentimestamps.org`, `https://bob.btc.calendar.opentimestamps.org`, `https://btc.calendar.catallaxy.com`, `https://finney.calendar.eternitywall.com`).
- **OpenTimestamps (`.ots`):** `glass_fragility_static_audit_v2.pdf.ots` certifies `glass_fragility_static_audit_v2.pdf` (SHA-256 `fa64a2379c82a8aab1bd860d0b01d62f5f389a8b2e9484ba62b3a4a0f11b589c`) — **Pending Bitcoin confirmation — submitted 2026-12-24 05:30 UTC** (calendars: `https://alice.btc.calendar.opentimestamps.org`, `https://bob.btc.calendar.opentimestamps.org`, `https://btc.calendar.catallaxy.com`, `https://finney.calendar.eternitywall.com`).

## Public Links & Third-Party Web Archives
- **Zenodo:** https://doi.org/10.5281/zenodo.25586790
- **GitHub:** https://github.com/david44hello/paper_glass-fragility-static-audit/tree/v2
- **Wayback Machine** (`https://doi.org/10.5281/zenodo.25586790`): `rate_limited` (Best-effort ping returned HTTP 429 (non-fatal))
- **Wayback Machine** (`https://github.com/david44hello/paper_glass-fragility-static-audit/tree/v2`): `unavailable` (Best-effort ping did not complete within 6s (TimeoutError: The read operation timed out))
- **Software Heritage** (`https://github.com/david44hello/paper_glass-fragility-static-audit`): `rate_limited` (Best-effort ping returned HTTP 429 (non-fatal))

## How Anyone Can Independently Verify This Proof

1. **Check that the artifact files match the signed manifest:**
   ```bash
   sha256sum -c SHA256SUMS.txt
   ```
2. **Verify the OpenTimestamps Bitcoin proof (no installation required):**
   - Drag and drop `SHA256SUMS.txt` and `SHA256SUMS.txt.ots` onto **https://opentimestamps.org**
   - Or drag and drop `glass_fragility_static_audit_v2.pdf` and `glass_fragility_static_audit_v2.pdf.ots` directly onto **https://opentimestamps.org**
   - Or from the command line (`opentimestamps-client`):
     ```bash
     ots verify SHA256SUMS.txt.ots
     ```
3. **Verify the instant RFC 3161 UTC timestamp with standard OpenSSL:**
   ```bash
   openssl ts -verify -in SHA256SUMS.txt.tsr -data SHA256SUMS.txt -CAfile /etc/ssl/certs/ca-certificates.crt
   openssl ts -reply -in SHA256SUMS.txt.tsr -text
   ```
