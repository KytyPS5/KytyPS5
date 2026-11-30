# PS5 `.pkg` streaming: source provenance and GPL review

Status: working document for the native C++20 PS5 package streaming feature in
KytyPS5. It records where each part of the implementation came from and how the
GPL-2.0-only licensing boundary is kept.

## Licensing position

- KytyPS5 is distributed under **GPL-2.0-only** (see `LICENSE`). Every file added
  by this feature carries `SPDX-License-Identifier: GPL-2.0-only`.
- Portions of the PS5 package/container parsing were adapted from **SharpEmu**
  (`src/SharpEmu.HLE/FileSystem/Pkg/*`), which is **GPL-2.0-only** (GPLv2),
  Copyright (C) 2026 SharpEmu Emulator Project. These portions are distributed
  under the same `GPL-2.0-only` license as this repository, and attribution is
  preserved in the affected headers and source files.
- The Kraken entropy decoder is an **independent implementation**. No code was
  copied, translated, or mechanically ported from `ooz`, SharpEmu's
  `Kraken.cs`, `pkg-to-anyps5`, `PS5PCEM`, `LibProsperoPKG`, or any other
  GPL-3.0 implementation. This is recorded per file in the `kraken/` headers.
- Reference decoders were used only as **offline behavioral oracles**: they were
  compiled separately outside the repository, fed test payloads, and their
  observed output (hashes, array boundaries, decoded bytes) was compared against
  the native decoder. No oracle source was included in KytyPS5 and no oracle
  tables were copied.

## Components and origin

| Area | Files | Origin |
| --- | --- | --- |
| Outer PFS, FIH, CNT, NAPS, inner PFS image | `src/common/pkg/ps5*.cpp/.h` | Adapted from SharpEmu (GPL-2.0-only), C++ original to KytyPS5 |
| Package node tree | `src/common/pkg/pkgNodeTree.*` | Adapted from SharpEmu `Ps5PackageSource`/`PkgPackage` (GPL-2.0-only) |
| Package archive registration, overlay identity | `src/common/archive.cpp`, `src/common/pkg/overlay*` | Original to KytyPS5 |
| Kraken bit reader, Huffman LUT, code lengths, array chain, block dispatch | `src/common/pkg/kraken/*` | Original independent implementation (GPL-2.0-only) |
| Decoded block cache / readahead | `src/common/pkg/pkgImageReader.*`, block cache module | Original to KytyPS5 |

## Independently derived structures

Where a decoder needs a numeric table, it is derived from the format rules in
this repository (`docs/pkg-kraken-format.md`) or generated at run time, never
copied from a reference implementation. In particular:

- Canonical Huffman lookup is built from the parsed code lengths at run time.
- The recent-distance slot update and the u32 length-escape cursor are
  implemented from the observed format semantics.
- Any Golomb-Rice parameter table used by the new-form code-length path must be
  generated from the Rice encoding definition and documented here before it is
  added; a literal table copied from a GPL-3.0 file is not acceptable.

## Correctness evidence

- Six production oracle vectors decode byte-identically to the reference
  outputs (`MATCH=6 MISMATCH=0 UNSUPPORTED=0`).
- The TABS metadata tail block decodes byte-exactly against the oracle
  (`83fd8284…d755c6` for the tail, `3e331810…64f88a` for chunk 0).
- Differential verification (`diffverify.cpp`) enumerates
  the mounted tree, hashes every readable file, repeats randomized partial
  reads, and re-hashes the source package before/after:
  - TABS: 371 files (355 inner-PFS + 16 `sce_sys` CNT metadata), 0 partial-read
    mismatches, source package SHA-256 unchanged.
  - Files that still fail are reported explicitly with block/stage/bit context;
    no zero substitution or partial output is returned.

## Malformed-input testing

`pkgfuzz.cpp` mutates and truncates valid Kraken payloads
and requires every run to end in either a clean, fully-written decode or a
`PkgException`. It is built with Clang 23 `-fsanitize=address,undefined` (the
system GCC 16 ASan/UBSan runtimes are not installed in this environment) and
run under `timeout`:

```
vector-0  (flags 0x02, 57344 B):  1000 iters  ok=93   rejected=907  bad_output=0
vector-3  (flags 0x22, 262144 B): 1000 iters  ok=50   rejected=950  bad_output=0
two-chunk (flags 0x33):           1000 iters  ok=0    rejected=1000 bad_output=0
```

No sanitizer report, crash, hang, or partially-written successful output was
observed.

## Enumeration accounting

For TABS the mounted tree exposes 371 files: 355 inner-PFS files plus 16 CNT
`sce_sys` metadata files (`imagedigs.dat`, `param.json`, icons, trophy data,
etc.). The earlier "355 files" figure counted only `LoadTree().files`, i.e. the
inner PFS, so no file is missing from the mount.

## Direct-PKG vs directory equivalence

The mounted reader was used once, outside normal execution, to materialize TABS
into `extract-tabs` (371 files, 5,207,699,894 bytes). The
emulator was then run twice with a cold pipeline cache, once with the `.pkg`
and once with the extracted directory. After normalizing timestamps, hex
addresses and numbers, the two logs had an **identical set of message shapes**;
both reached the expected title ID and `Initialized: Graphics`, with **0 ERROR
lines** each. The only earlier differences were pipeline-cache warmth and
shader-progress ordering, both runtime-state effects.

## Regression suite

An isolated full build of the exact final tree (snapshot SHA-256 identical
except deliberately stripped submodule gitlinks) builds `kyty_tests` with
`NINJA_EXIT=0`. `ctest -j4` over **86 tests** gives **54 passed / 32 failed /
0 not run**. The failures are:

- **31 Vulkan tests**: the host's only ICDs are RADV POLARIS10 (RX 580, reports
  `robustStorageBufferAccessSizeAlignment = 4`) and llvmpipe (no barycentrics /
  64-bit atomics). The harness gate rejects both. Reproduced with the
  pre-existing binary, so this is environmental.
- **1 `vdecsw` test**: `VdecswTests:345: !output.valid` (legacy `Flush` behavior),
  also reproduced with the pre-existing binary.

No package, cache, overlay, launcher or archive test regressed. `pkg_format` and
`pkg_kraken` pass, as do `psml` and all four `emulator_*_cli` tests.

## Performance and read-only evidence

Harness: `pkgbench` (+ `README-bench.md`, raw logs).
Measured on a frozen build of the final decoder:

| metric | TABS | Deadzone | Demon's Souls |
|---|---|---|---|
| package / files / logical | 1.6 GiB / 371 / 4.97 GiB | 16.4 GiB / 103 / 21.2 GiB | 51.0 GiB / 223,263 / 84.0 GiB |
| metadata open | 222 ms | 123 ms | 4.48 s (tree of 223k entries) |
| eboot first / second pass | 106 / 1,260 MiB/s | 667 / 1,866 MiB/s | 932 / 1,929 MiB/s |
| random 256 KiB first / second | 98 / 170 MiB/s | 108 / 789 MiB/s | 133 / 1,055 MiB/s |
| concurrent 4 / 8 threads | 385 / 457 MiB/s | 553 / 521 MiB/s | 1,489 / 1,310 MiB/s |
| peak RSS | 659 MiB | 784 MiB | 1,886 MiB |

`KYTY_PKG_STATS` on a concurrent stress run reports cache hits, misses,
decodes, coalesced waits, evictions and bytes decoded. The cache is bounded at
256 MiB for base+update combined.

Integrity (`pkgbench all` plus `integrity-check.sh`):

- All three packages keep an identical SHA-256 before/after.
- TABS full stream: 371/371 files, 4,966 MiB, 0 failures, `new_files=0`,
  `removed_files=0` (only the harness's own logs changed free space).
- The archive interface exposes only `Find`, `List`, `Read`; the host file is
  opened `O_RDONLY|O_CLOEXEC`; there is no writable reader API.
- Cold-disk caching could not be forced (no permission to drop caches, and
  `posix_fadvise(DONTNEED)` did not evict on this host). First-vs-second pass
  and warm numbers are the defensible ones; frame-time was not measured because
  the emulator has no headless fixed-frame mode.

## Final coverage

All supplied packages verify completely with `read_errors=0` and
`partial_mismatch=0`: TABS (371 files, 5.2 GB), Deadzone Rogue (103 files,
22.3 GB) and Demon's Souls (223,263 files, 88.1 GB). Every block decoded,
including compact array headers, dual-split arrays, post-excess-continuation
headers and stored verbatim chunks, and every source package keeps its SHA-256
before/after.

## Known limitations at the time of writing

- Genuine matching base + update overlay verification awaits a real package pair;
  only same-package overlay and title-mismatch rejection have been exercised.
- With an active update overlay, the emulator's system-init still reads the
  base package's `sce_sys/param.json` before the overlay is mounted; title
  compatibility is enforced separately. This ordering should be revisited with
  a genuine pair.
- No independent third-party extraction of these retail packages exists in this
  environment. The differential runs prove internal consistency (repeat reads
  match, partial reads match, package bytes unchanged) and PKG-vs-directory
  equivalence; the directory fixture itself was produced by this reader.
- Rendering/gameplay remains limited by unrelated emulator GPU gaps, which also
  occur with directory loading and are outside this feature's scope.
