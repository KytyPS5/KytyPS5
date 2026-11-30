# Kraken research — provenance and license boundary

> Historical research log. For the current, shipped state of the whole PS5
> package streaming feature (container parsing, cache, overlay, verification),
> see `docs/pkg-streaming-provenance.md`. The sections below are kept as the
> record of what was inspected and why the decoder was built independently.

This file records what was inspected for the Kraken research track, which
references supplied the format facts, and what was deliberately **not** used.
It accompanies `docs/pkg-kraken-format.md` and `krakenDecoder.h`.

## What was inspected (read-only)

| Source | Location | License statement observed |
| --- | --- | --- |
| SharpEmu `Kraken.cs` | `shared/projects-dev/kytyps5-dir/sharpemu/src/SharpEmu.HLE/FileSystem/Pkg/Kraken.cs` | Header: `Copyright (C) 2026 SharpEmu Emulator Project`, `SPDX-License-Identifier: GPL-3.0-or-later`. States it is ported from pkg-to-anyps5 `src/kraken.rs`, following PS5PCEM `src/pkg/kraken.zig` and the LibProsperoPKG managed decoder, all GPL-3.0-or-later. |
| KytyPS5 root license | `LICENSE` | GNU General Public License version 2 (full text). |
| KytyPS5 README license section | `README.md`, "License" | Explicitly `GPL-2.0-only`; Kyty-derived code is MIT and preserved in `LICENSES/Kyty-MIT.txt`. |
| KytyPS5 Kyty license | `LICENSES/Kyty-MIT.txt` | MIT License, `Copyright (c) 2021 InoriRus`. |
| Existing pkg code style | `src/common/pkg/*.h`, `packageError.h` | Conventions reused: include guards, `Common::Pkg` namespace, `PkgError` / `PkgException` failure path, tabs, C++20. |

Only the SharpEmu file's **header, comments and high-level control-flow
shape** were read. Its implementation body was not extracted, transliterated
or adapted.

## Public references for the format facts

- SharpEmu `Kraken.cs` header (local, read-only): provenance chain and the
  statement that tANS, RLE and recursive entropy blocks are rejected.
- [pkg-to-anyps5 README](https://github.com/awake-devel/pkg-to-anyps5#readme):
  `naps_pkg_layout.dat` 9-byte CblockInfo records, 256 KiB `pfs_image.dat`
  blocks, header-stripped Kraken, and the documented limits (tANS / RLE /
  recursive unsupported).
- [pkg-to-anyps5 `src/kraken.rs`](https://github.com/awake-devel/pkg-to-anyps5/blob/main/src/kraken.rs):
  module-level format description and the per-chunk flag bit names, read as
  documentation only. GPL-3.0-or-later.
- [pkg-to-anyps5 `src/naps.rs`](https://github.com/awake-devel/pkg-to-anyps5/blob/main/src/naps.rs):
  NAPS section strides, the 9-byte record bit fields, `EvenComp =
  clen_even_minus_1 + 1`, the Kraken predictor bit and the flag composition.
  GPL-3.0-or-later.
- [LibProsperoPKG `KrakenDecoder.cs` header comments](https://github.com/SvenGDK/LibProsperoPKG/blob/main/src/LibProsperoPkg/PFS/Compression/Oodle/KrakenDecoder.cs):
  independent description of sub-chunk geometry, literal models and entropy
  array types 0/2/4 versus unsupported 1/3/5. GPL-3.0.
- [LibProsperoPKG implementation status](https://github.com/SvenGDK/LibProsperoPKG/blob/main/docs/implementation-status.md):
  scope statements about `nwonly` inner compression, Huffman arrays and
  supported versus stored blocks, plus the Kraken-specific facts used in the
  bitstream notes: the 16-byte PFSv3 boundary table, even/odd chunks up to
  128 KiB, header-stripped blocks, `chunkEnd - 16` match-start cap,
  compress-vs-store rule `comp <= (uncomp * 15) >> 4`, excess mode for long
  matches, type-2 Huffman arrays for the four streams with a "three-stream
  split", single-table offset mode, and both code-length encodings.
- [pkg-to-anyps5 wiki — Package Format](https://github.com/awake-devel/pkg-to-anyps5/wiki/Package-Format):
  prose layer-by-layer description used for the FIH fields, the readable
  `PPRPLAIN-NOAUTH!` outer-PFS seed, NAPS section strides and the 6-byte
  file-offset kind byte (`0x40` = mount size/sparse), the 256 KiB logical
  blocks, the one-or-two 128 KiB header-stripped chunks, and the supported
  versus rejected entropy types. Read as documentation, not as source code.
- Supplied FPKG test images (header-level, read-only; not redistributed).
  First 64 MiB of each only: both are finalized `\x7FFIH` debug images
  (signed byte `0x00`, format version `3`) with the PFS segment at `0x10000`.
  No inner-image filename, PFS superblock magic or Kraken block was present in
  that window, so no bitstream field was byte-verified from them.
- [PS5PCEM](https://github.com/iStark/PS5PCEM): identified as the upstream
  reference in the chain above; no source from it was read for this track.

The documentation bullets above were consulted as **prose only** while
extending `docs/pkg-kraken-format.md`. No GPL-3.0 implementation body
(`kraken.rs`, `Kraken.cs`, `kraken.zig` or any lookup table) was read,
translated or copied for that update; details not stated in these legal
sources were recorded as open questions instead.

## What was NOT used

- No line of SharpEmu `Kraken.cs`, pkg-to-anyps5 `kraken.rs` / `naps.rs`,
  PS5PCEM, or LibProsperoPKG source was copied, ported, translated or
  mechanically reformatted into KytyPS5.
- No constants or lookup tables were brought over: no `CodePrefixOrg`, Rice
  value/length tables, seed/huffman LUTs, bit-reader layout, newLZ table
  reader, offset/length unpacking, excess framing logic, literal models or
  command parser.
- No binary fixtures, test vectors, compressed blocks or game assets from
  those projects were imported.
- No SharpEmu code from other subsystems was reused here; this track is
  independent of the earlier GPL-2.0-only attributions already present
  in `src/common/pkg/`.
- No Sony code, keys, decryption routines or retail/encrypted material: the
  stub operates only on already-plaintext block geometry and refuses
  compressed blocks.
- Phase 1 adds original primitives only: `kraken/bitReader.h` (LSB-first
  forward/backward readers), `kraken/huffman.h` (textbook canonical Huffman
  from explicit code lengths, max 11 bits), `kraken/entropyArray.h` (stored
  short/long forms decoded; Huffman headers bounds-checked then deferred;
  tANS/RLE/recursive rejected). Full chunk/newLZ decode, PS5 code-length
  table parsing and payload reconstruction remain pending.
- The block dispatcher still terminates `Kraken` blocks with
  `PkgError::UnsupportedCompression`; stored copies and sparse zero-fill are
  ordinary C++ written for this project's `PkgError` interface.

## License and IP note

KytyPS5 is **GPL-2.0-only** (`LICENSE`, `README.md`). The Kraken
implementations inspected for this track are **GPL-3.0-or-later** (SharpEmu
`Kraken.cs`, pkg-to-anyps5, PS5PCEM, LibProsperoPKG). GPL-2.0-only and
GPL-3.0-or-later code cannot be combined or redistributed in one program: a
source copy or translation of those decoders would create a derivative work
that this project cannot lawfully ship. That is the reason this track stopped
at format research plus an explicit unsupported stub.

Facts about a file format are not themselves protected code, but Kraken/newLZ
is a third-party compression technology. This document records only public,
independently verified format observations; it makes no claim to any Sony,
RAD Game Tools, Epic or upstream-project rights. Neither KytyPS5 nor this
research is affiliated with or endorsed by those parties.

Phase 1 was designed clean-room from public format descriptions, reviewed
for the license boundary above, kept separate from any GPL-3.0-derived
source, and tested with hand-built vectors plus `KrakenUnitTests` (bit
reader, canonical Huffman, stored short/long forms, truncation and
over-subscription cases). Full-chunk decode remains unwired: callers still
receive a stable `UnsupportedCompression` error rather than fabricated output.

## Phase 2 additions

This section was appended after Phase 1; everything above remains the
historical record. The "Phase 1 adds original primitives only" bullet above
describes Phase 1, not the current state: Phase 2 extends that set with the
files listed below.

### Files added in Phase 2

Each file was designed from `docs/pkg-kraken-format.md` plus this project's own
decisions. No GPL-3.0 implementation body (ooz, SharpEmu `Kraken.cs`,
pkg-to-anyps5 `kraken.rs` / `naps.rs`, PS5PCEM or LibProsperoPKG) was opened,
read, copied, ported or adapted for any of them; no constants, lookup tables,
binary fixtures or test vectors were imported. Every file carries either an
SPDX `GPL-2.0-only` tag or an explicit in-source no-copy provenance comment.

| File | Original addition (own design) |
| --- | --- |
| `kraken/huffmanTables.h/.cpp` | Old run-length code-length alphabet and canonical 11-bit LUT; new Golomb form explicitly unsupported. |
| `kraken/newlzBitstream.h/.cpp` | Shared forward/backward bounded bit window with a no-cross invariant; fixed-width reads only. |
| `kraken/lzMatcher.h/.cpp` | Reconstruction of one newLZ chunk from already-decoded literal/command/offset/length arrays. |
| `kraken/storedChunk.h/.cpp` | Sparse / verbatim / bare-entropy chunk split and dispatch; newLZ refused with geometry. |
| `kraken/chunkFrame.h/.cpp` | NAPS-derived one-/two-chunk framing, 8-byte seed copy, excess control reporting. |
| `kraken/matchCore.h/.cpp` | Replay of decoded literal runs and back-reference matches into a bounded output. |
| `kraken/codeLengthsNew.h/.cpp` | Entropy-header location plus all-UNKNOWN new-form placeholders; new form stops at the exact bit. |
| `kraken/literalModel.h/.cpp` | Raw and delta/sub literal application to a bounded output window. |
| `kraken/excessFraming.h/.cpp` | Excess control/0x1F-0xFF continuation parsing with a bounded trailing window. |
| `kraken/offsetLength.h/.cpp` | Dual-frontier offset/length bit window; variable-length codes deliberately deferred. |
| `kraken/chunkDecode.h/.cpp` | Composition seam for one block; a newLZ path is refused with full framing geometry. |
| `kraken/huffmanPayload.h/.cpp` | Canonical Type2/Type4 payload decode from caller-supplied splits; packed 0xFF escape deferred. |

### What Phase 2 still refuses

Variable offsets and lengths, new-form Golomb/Rice code lengths, the packed
literal/length 0xFF escape, and a non-zero excess trailing count all terminate
with `PkgException(PkgError::UnsupportedCompression)` and a diagnostic that
names the stop position or the block geometry. No plausible-looking byte value
or table is invented for an unknown field. Byte-level format details that were
not available from the legal sources remain the open questions in
`docs/pkg-kraken-format.md` §8 and §11 and were not resolved by inspecting any
GPL-3.0 implementation.

### Review and current boundary

The independent review is recorded in `kraken/REVIEW.md` (snapshot 2026-11-30
~14:23 UTC, 30 files). It finds all files PASS on clean-room originality and
on span/index bounds checks; a keyword grep over `kraken/*.h/.cpp` returns only
provenance comments, and all 15 `.cpp` files pass syntax-only compilation.
`DecodeInnerBlock` in `krakenDecoder.h` still returns `UnsupportedCompression`
for Kraken blocks. At the snapshot the Phase 2 `.cpp` files were not listed in
`src/common/CMakeLists.txt` (only the three Phase 1 sources were), the
Phase 2 test files had no CMake target, and no real Kraken block had been
byte-verified. Those integration and verification gaps must be closed by their
respective owners before a full-decode milestone; they are not evidence that
any Phase 2 file was derived from GPL-3.0 source.
