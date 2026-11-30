# Task G — Independent review: Kraken Phase 2 primitives

Scope: review and provenance only. No code, `docs/pkg-kraken-format.md`, tests,
CMake, archive, launcher or graphics files were modified by this task.

Snapshot: 2026-11-30 ~14:23 UTC. `src/common/pkg/kraken/` contains **30 files
(15 `.h` / 15 `.cpp` pairs)**. The directory was actively being extended by
other work while this review was made; the inventory below is the state at the
snapshot time. Files added afterwards are not covered.

## Verdict summary

| Check | Result |
| --- | --- |
| Originality / clean-room provenance for every file | **PASS** (all 30) |
| `DecodeInnerBlock` still returns `UnsupportedCompression` for Kraken | **PASS** |
| No GPL-3.0 text / no copied code in tree (keyword grep) | **PASS** (matches are `//` provenance comments only) |
| Bounds-check audit (every span/index access guarded) | **PASS** (all 30) |
| Syntax-only compile of all 15 `.cpp` | **PASS** (15/15 with `g++ -std=c++20 -fsyntax-only -fexceptions -Isrc`) |
| Build/test integration and real-block verification | **FAIL — remaining gaps below** |

Per-file verdicts are in section 1; each file is **PASS** on both originality
and bounds. The FAIL items are integration/verification gaps outside the files
owned by this task.

## 1. File inventory — one-line originality note + PASS/FAIL

Every note below asserts: designed from `docs/pkg-kraken-format.md` plus this
project's own decisions; no GPL-3.0 source was opened, read, copied or ported.
"Bounds" refers to section 4.

| File | Originality note (one line) | Bounds | Verdict |
| --- | --- | --- | --- |
| `bitReader.h` | Own LSB-first forward/backward reader declarations with explicit no-copy header. | PASS | **PASS** |
| `bitReader.cpp` | Hand-written refill/peek/take; short input fails instead of wrapping. | PASS | **PASS** |
| `entropyArray.h` | Own entropy-type dispatcher: stored decoded, Huffman deferred, tANS/RLE/recursive rejected. | PASS | **PASS** |
| `entropyArray.cpp` | Own short/long stored-array parser with truncation/overrun guards; no upstream tables. | PASS | **PASS** |
| `huffman.h` | Own textbook canonical Huffman interface, 11-bit maximum, from explicit code lengths. | PASS | **PASS** |
| `huffman.cpp` | Own O(bits) canonical symbol walk; over-subscription and truncation rejected. | PASS | **PASS** |
| `huffmanTables.h` | Own run-length code-length alphabet and canonical-LUT declarations. | PASS | **PASS** |
| `huffmanTables.cpp` | Own old run-length code-length parser and LUT builder; new Golomb form explicitly unsupported. | PASS | **PASS** |
| `lzMatcher.h` | Own decoded-array contract for one newLZ reconstruction; parses no bitstream. | PASS | **PASS** |
| `lzMatcher.cpp` | Own byte-at-a-time LZ reconstruction with cursor, offset and output-capacity guards. | PASS | **PASS** |
| `newlzBitstream.h` | Own shared forward/backward bit window with a no-cross invariant. | PASS | **PASS** |
| `newlzBitstream.cpp` | Own fixed-width reads behind a frontier check; variable codes deferred. | PASS | **PASS** |
| `storedChunk.h` | Own sparse / verbatim / bare-entropy chunk dispatcher interface. | PASS | **PASS** |
| `storedChunk.cpp` | Own two-chunk split and verbatim/entropy decode; newLZ refused with geometry. | PASS | **PASS** |
| `chunkFrame.h` | Own NAPS-derived one-/two-chunk framing plus seed/excess interface. | PASS | **PASS** |
| `chunkFrame.cpp` | Own geometry derivation with strict split bounds; non-zero excess refused. | PASS | **PASS** |
| `matchCore.h` | Own `MatchOp` model for replaying already-decoded literal/match ops; no bitstream parsing. | PASS | **PASS** |
| `matchCore.cpp` | Own `ApplyOps` with source/destination capacity, offset and overlap checks. | PASS | **PASS** |
| `codeLengthsNew.h` | Own header locator with all-UNKNOWN new-form placeholders; no invented wire fields. | PASS | **PASS** |
| `codeLengthsNew.cpp` | Own header-size skip and old-form delegation; new form stops at the exact bit and reports Unsupported. | PASS | **PASS** |
| `literalModel.h` | Own raw / delta-sub literal application interface. | PASS | **PASS** |
| `literalModel.cpp` | Own `ApplyLiterals` with destination cap and guarded delta reference. | PASS | **PASS** |
| `excessFraming.h` | Own control/continuation framing contract; trailing u32 contents not interpreted. | PASS | **PASS** |
| `excessFraming.cpp` | Own control-byte parser with continuation, overflow and window bounds checks. | PASS | **PASS** |
| `offsetLength.h` | Own dual-frontier offset/length bit-window interface; variable codes deferred. | PASS | **PASS** |
| `offsetLength.cpp` | Own fixed-width extraction with a frontier-cross guard; variable codes refuse with position. | PASS | **PASS** |
| `chunkDecode.h` | Own composition seam for one block (framing + stored chunks + entropy). | PASS | **PASS** |
| `chunkDecode.cpp` | Own block composition; newLZ refused with full geometry, no payload bytes guessed. | PASS | **PASS** |
| `huffmanPayload.h` | Own Type2/Type4 canonical payload interface with caller-supplied splits. | PASS | **PASS** |
| `huffmanPayload.cpp` | Own LUT + frontier-occupancy decode; truncated code/crossing guarded, 0xFF escape deferred. | PASS | **PASS** |

## 2. `DecodeInnerBlock` check

Command: `grep -rn "DecodeInnerBlock" src/common/`

Single definition at `src/common/pkg/krakenDecoder.h:46`. The Kraken case
(lines 68–74) is unchanged and still terminates with:

```cpp
case InnerBlockKind::Kraken:
    PkgFail(PkgError::UnsupportedCompression,
            "Kraken-compressed inner blocks are not supported");
```

**PASS** — no compressed Kraken inner block is decoded through the dispatcher.

## 3. GPL-3.0 text / keyword check

Command:
`grep -ri "ooz\|SharpEmu.*Kraken\|pkg-to-anyps5\|PS5PCEM" src/common/pkg/kraken --include=*.h --include=*.cpp`

Result: 24 matching lines across 23 files. **Every match is a `//` comment**
asserting that no code was copied (e.g. `// No code from ooz, pkg-to-anyps5,
PS5PCEM or LibProsperoPKG was ...`). No matching line contains C++ code.

Additional check: `grep -riE "GNU GENERAL PUBLIC LICENSE|Version 3, 29 June|SPDX-License-Identifier: GPL-3" src/common/pkg/kraken --include=*.h --include=*.cpp`
→ **no matches**. Code files that carry an SPDX tag use
`GPL-2.0-only`, matching the project license.

**PASS** — no GPL-3.0 text or GPL-derived implementation is present in the tree.

## 4. Bounds-check audit summary

All span/array accesses found were guarded before indexing. Representative
guards, by module:

- **bitReader**: `Refill` checks `m_byte < m_data.size()` (forward) and
  `m_byte > 0` before decrement (backward); `Take` rejects 0 / >24-bit counts
  and requires `Ensure`; `Consume` resets rather than underflowing. `Peek`'s
  `count == 32` branch is dead but harmless (`count > 24` returns early).
- **entropyArray**: empty-input check before `input[0]`; 2-/3-byte header
  checks before short/long length reads; `input.size() < header + length`
  before `insert`; Huffman types check header presence then throw.
- **huffman / huffmanTables**: per-symbol lengths checked `<= MaxBits`;
  `count[bits-1]`/`count[bits]` stay in a `MaxBits+2` array; over-subscription
  rejected before table build; `Decode`/`DecodeSymbol` write only inside
  `out` / a `1<<11` LUT indexed by an 11-bit `Peek`, then `Ensure(length)`
  before `Consume`. Run lengths in `ParseCodeLengths` are checked with
  `run > count - pos` (no underflow since `pos <= count`).
- **huffmanPayload**: frontier `hi > window.size()*8` rejected; `PeekBit`
  checks offset and global bit index; `Consume` rejects counts past the
  frontier and any bit already occupied by the opposite frontier; midpoint /
  half / byte-split values are all range-checked before `DecodeRegion`;
  `out.assign(want, 0)` plus `midpoint <= want`, `halfSymbols <= want`,
  `midpointSecond <= want - halfSymbols` keep every `out[position]` in range.
- **lzMatcher / matchCore / literalModel**: seed capped at 8 bytes; literal,
  length and offset cursors checked against their spans before indexing;
  delta-sub reads only when `written >= recent[0]` and `recent[0] != 0`;
  every write checked against `maxOutput` / `capacity`; `matchLength` checked
  against `maxOutput - out.size()`; `recentIdx >= 4` rejected.
- **newlzBitstream / offsetLength**: `CanTake` enforces `1..32` bits and
  `count <= capacity - used` with a defensive `used > capacity` guard; forward
  byte index `bit >> 3` and backward byte index `size - 1 - (bit >> 3)` are
  therefore in range. `GapBits()` in `newlzBitstream` relies on the maintained
  invariant `fwd + bwd <= capacity`; `offsetLength` additionally checks
  `WindowsCrossed()` first.
- **storedChunk / chunkFrame / chunkDecode / codeLengthsNew / excessFraming**:
  destination and payload sizes compared to geometry before any copy;
  `evenComp` validated inside the payload; `payload.first/subspan` use
  validated counts; seed copies require 8 bytes in both spans; excess count
  overflow and full trailing-window fit checked before `subspan`;
  `Ensure(8)`/guarded `Take` precede every `UnsupportedCompression` refusal.

Result: **PASS** for all 30 files. No unguarded span access was found.
(Theoretical caveat: `offsetLength` saturates `capacityBits` at `SIZE_MAX` if a
span exceeded `SIZE_MAX/8` bytes; unreachable with real allocations.)

Bit-order convention is self-consistent across the three Huffman decoders —
all treat the first consumed bit as the canonical code MSB (`huffman.cpp`
builds an MSB-first integer, `huffmanTables.cpp` reverses the canonical code
into the LSB-first peek, `huffmanPayload.cpp` shifts left). It remains an
**unverified original design decision**, not a byte-verified format fact.

## 5. Remaining gaps blocking K3

No explicit K1/K2/K3 definition exists in-tree; K3 is read here as the milestone
where a real Kraken inner block is decoded through the dispatcher rather than
refused. On that reading, K3 is **blocked**:

1. **Build integration (integration blocker).** `src/common/CMakeLists.txt`
   lists only 3 of 15 kraken `.cpp` files (`bitReader.cpp`, `huffman.cpp`,
   `entropyArray.cpp`). The other 12 — `chunkDecode`, `chunkFrame`,
   `codeLengthsNew`, `excessFraming`, `huffmanPayload`, `huffmanTables`,
   `literalModel`, `lzMatcher`, `matchCore`, `newlzBitstream`, `offsetLength`,
   `storedChunk` — are not compiled or linked. All 15 pass syntax-only compile,
   so this is a CMake-listing gap, not a source defect. Not fixed here (CMake out
   of scope).
2. **Test integration (integration blocker).** Only `KrakenUnitTests.cpp` is in
   a CMake target (`pkg_kraken_tests`, `EXCLUDE_FROM_ALL`).
   `KrakenChunkTests.cpp`, `KrakenVectorTests.cpp` and
   `PkgStoredDifferentialTests.cpp` exist but have no target, so the Phase 2
   primitives have no compiled test coverage.
3. **Dispatcher not wired (integration blocker).** No `src/` caller outside
   `kraken/` uses `DecodeChunk` or any `Common::Pkg::Kraken` primitive;
   `DecodeInnerBlock` still throws `UnsupportedCompression` for Kraken. The new
   code is currently standalone.
4. **newLZ is still refused (functional blocker).** Variable offsets/lengths
   (`offsetLength`), new-form Golomb code lengths (`codeLengthsNew`), packed
   0xFF escapes (`huffmanPayload`), and non-zero excess counts
   (`excessFraming`, `chunkFrame`) all deliberately throw
   `UnsupportedCompression`. Even once built and wired, a genuinely compressed
   block cannot be decoded.
5. **No byte-level verification (functional blocker).** No Kraken block was
   decoded from a supplied ROM; docs §8 and §11 open questions (array ordering,
   command layout, offset scaling, midpoint/frontier placement, excess
   encoding, new-form code lengths, etc.) are unresolved. All bit-window and
   split conventions are self-consistent original choices with no oracle
   output to confirm them.
6. **License boundary (policy constraint).** KytyPS5 is GPL-2.0-only while all
   public Kraken decoders consulted for facts are GPL-3.0(-or-later). Any move
   past the stub must stay clean-room; consulting those implementations to
   resolve the open questions is not an option.
7. **Documentation drift (hygiene, not a code blocker).**
   `docs/pkg-kraken-format.md` §9 still states "No decoder code was written,
   no file under `src/common/pkg/kraken/*.cpp` or `*.h` was modified", which is
   no longer true after Phase 2. Not edited here (docs file out of scope).

Items 1–3 must be owned by the build/test integrator; 4–5 require verified
format facts and additional clean-room implementation before K3 can pass.
