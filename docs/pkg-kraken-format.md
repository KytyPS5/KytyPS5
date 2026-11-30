# PS5 inner-image Kraken blocks — factual bitstream specification

Research notes for KytyPS5. This document records **format facts** for the
header-stripped Kraken/newLZ blocks stored in `pfs_image.dat` inside finalized
(`\x7FFIH`) PS5 packages. It is a specification of the bytes, not a decoder
design and not a port of any existing implementation. See
[`src/common/pkg/krakenProvenance.md`](../src/common/pkg/krakenProvenance.md)
for references, licensing and the clean-room boundary.

## 0. Evidence tiers and reading this document

Statements below are tagged by how they were established, so that a reader can
tell a byte-level observation from a documented claim:

| Tag | Meaning |
| --- | --- |
| **[doc]** | Stated in public *prose* documentation (project README/wiki, implementation-status notes, or the header comments already recorded in the provenance file). No GPL-3.0 implementation body was read to obtain it. |
| **[phase1]** | Visible in KytyPS5's own original Phase 1 primitives under `src/common/pkg/kraken/` (bit readers, canonical Huffman, entropy-array dispatcher). |
| **[ROM]** | Directly observed in the two supplied packages (read-only, first 64 MiB only). |
| **[open]** | Not independently verifiable from the legal sources above; listed in [Open questions](#8-open-questions). |

A fact may carry more than one tag. Nothing in this document was derived by
reading, translating or copying GPL-3.0 decoder source. Where the public
sources disagree or a detail is only asserted by one of them, it is moved to
Open questions rather than presented as settled.

## 1. Storage layers and block placement

### 1.1 Package → outer PFS → inner image [doc]

A finalized `\x7FFIH` package contains an outer PFS image. That image carries
`pfs_image.dat`, the plaintext inner filesystem image, and
`naps_pkg_layout.dat`, the table that describes how inner-image bytes are
stored. `pfs_image.dat` is a concatenation of 256 KiB (0x40000) logical blocks;
each block is verbatim bytes, a sparse (zero-filled) region, or a
Kraken-compressed payload with **no Oodle block header**. All placement and
size information comes from NAPS, not from a leading magic in the block. The
only readable outer-PFS seed is `PPRPLAIN-NOAUTH!`; any other seed denotes an
encrypted filesystem that is out of scope here. [doc]

The inner layout is the flat mode `0x10`. The inner superblock, inodes and
directories are placed after the last file in logical order; the tool chains
that read these images look for a version-2 superblock whose block count times
block size equals the NAPS mount size. [doc]

### 1.2 NAPS geometry [doc]

`naps_pkg_layout.dat` begins with a packed 16-byte header of counts, followed
by fixed-stride sections in this order:

| Section | Stride | Content |
| --- | --- | --- |
| Outer-block digests | 8 bytes | per 64 KiB outer block |
| Shuffle patterns | 8 bytes | pattern selector storage |
| File-offset entries | 6 bytes | 5-byte logical offset plus a kind byte; kind `0x40` marks the mount size and sparse regions |
| u2c entries | 10 bytes | uncompressed-block → compressed-block mapping |
| `CblockInfo` records | 9 bytes | one per 256 KiB logical block |

The u2c table is not at a fixed alignment in every package: some images pad the
file-offset table to 16 bytes, others start u2c immediately after it. Readers
try both placements and keep the one whose blocks cover the image exactly;
if both would work, the layout is refused rather than guessed. [doc]

The header counts the inner image in 64 KiB outer blocks; the logical
compression unit is 0x40000 (256 KiB). The CblockInfo table therefore has one
record per logical 256 KiB block, even though the outer digests are 64 KiB
granular.

### 1.3 `CblockInfo` bit fields [doc]

A data record is nine bytes: an eight-byte little-endian low word plus one
high byte. The fields used by the block dispatcher are:

| Bits (low word) | Field | Meaning |
| --- | --- | --- |
| 0..17 | `coffset_mod` | byte offset within the 256 KiB block |
| 18 | run-base flag | distinguishes a run-base record from a data record |
| 38..54 | `clen_even_minus_1` | stored length of the first ("even") chunk, minus one |
| 56..58 | `kde_predictor` | codec/predictor bits; bit 1 marks a Kraken block |
| 59..62 | `shuffle_idx` | shuffle pattern selector |

A run base holds twice the 256 KiB block index in a separate field and is
paired with the next record to form an on-disk offset. The value
`clen_even_minus_1 + 1` is **EvenComp**: the compressed length of the first
Kraken chunk. [doc]

### 1.4 Read-only observations from the supplied packages [ROM]

Both supplied FPKG images were inspected at header level only (first 64 MiB,
read-only):

| Property | Test FPKG A | Test FPKG B |
| --- | --- | --- |
| Magic | `\x7FFIH` | `\x7FFIH` |
| Signed byte (offset 5) | `0x00` (debug / fake-signed) | `0x00` (debug / fake-signed) |
| Format version (offset 6, u16) | `3` | `3` |
| PFS offset (offset 0x10, u64) | `0x10000` | `0x10000` |
| Stored PFS size (offset 0x18) | ≈ 17.14 GB | ≈ 1.61 GB |

Within the first 64 MiB of either file there is no `pfs_image.dat`, no
`naps_pkg_layout.dat`, no PFS superblock magic `20130315` (byte pattern
`15 03 13 20` or `20 13 03 15`), and no `PPRPLAIN-NOAUTH!` string. The bytes
at `0x10000` in both files are identical and begin with the PS5 SELF magic
`54 14 f5 ee`, consistent with a data-first
outer image whose first file is a common bootstrap module rather than with a
superblock-first layout. The bulk of each package (and the NAPS-described
inner image with its Kraken blocks) lies beyond the 64 MiB inspection window.
**No Kraken block was isolated from the supplied ROMs, so the bitstream facts
in sections 2–6 remain documentation-derived and are not byte-verified here.**
[ROM]

## 2. Chunk framing

### 2.1 Header stripping [doc]

Ordinary Oodle blocks carry an Oodle block header (magic, compressed and
uncompressed lengths, flags). These inner-image blocks do not: the stored
payload begins directly with the compressed data. Every piece of framing
information — stored length, uncompressed length, codec flags and the chunk
split point — comes from the NAPS `CblockInfo` record and the surrounding
file-offset table. There is no leading magic inside a Kraken payload to
validate against; a malformed block can only be detected by bounds checks and
by the decoder failing to produce the expected output size. [doc]

### 2.2 EvenComp split and the 128 KiB chunk limit [doc]

A single Kraken chunk decodes at most 0x20000 bytes (128 KiB). A 256 KiB
logical block is therefore:

- **one chunk** when its uncompressed length is at most 0x20000 bytes, or
- **two independent 128 KiB chunks** otherwise.

EvenComp splits the *stored* payload: chunk 0 occupies the first `EvenComp`
bytes and chunk 1 occupies the remaining stored bytes. A block that is not
split has no second chunk (the remainder is empty). This split is orthogonal
to the uncompressed size: a two-chunk block can still have a very short second
chunk. [doc]

### 2.3 Flag byte [doc, phase1]

Flags handed to a Kraken decoder are composed as

```
flags = kde_predictor | (shuffle_idx << 4)
```

where the three low bits come from the predictor field and the next three bits
from the shuffle field of the CblockInfo record. The flag byte describes the
two sub-chunks independently: the low nibble is for chunk 0 and the high
nibble for chunk 1.

| Bit | Scope | Meaning |
| --- | --- | --- |
| `0x01` | chunk 0 | literal model: set = sub/delta literals, clear = raw literals |
| `0x02` | chunk 0 | chunk uses newLZ; clear = a bare entropy array |
| `0x10` | chunk 1 | literal model, same encoding as chunk 0 |
| `0x20` | chunk 1 | chunk uses newLZ; clear = a bare entropy array |
| `0x40` | chunk 1 | restart: chunk 1 starts a fresh decoding window instead of continuing chunk 0 |

Bit `0x04` (unused chunk-0 high bit) and bit `0x80` have no documented meaning
in these images. [doc]

Chunk 0 always starts at output position 0, so a restart bit on chunk 0 would
carry no meaning. A restarted chunk 1 gets its own seed and cannot
back-reference chunk 0; otherwise it continues the same output window and may
reference earlier bytes. [doc] The exact output *placement* of a restarted
chunk is discussed in [Open questions](#8-open-questions).

### 2.4 Verbatim and sparse cases [doc, phase1]

When a chunk's stored length equals its uncompressed length, the payload is a
verbatim copy regardless of the newLZ bit. A sparse block stores no bytes and
the destination is zero-filled; it never enters the Kraken path. Stored,
sparse and Kraken are the three inner-block kinds recognized by the current
KytyPS5 dispatcher. [doc, phase1]

## 3. newLZ chunk bitstream

This section describes the fields present in a chunk whose `newLZ` flag is
set. A chunk without that flag is a single bare entropy array (section 4).

### 3.1 Seed prefix [doc]

A seeded chunk begins with an 8-byte **literal seed** copied verbatim to the
output before any entropy-coded data is read. The seed is the initial content
of the LZ window; it is what allows the first matches in a chunk to
back-reference bytes that were never encoded as literals. [doc]

Three unrelated things are called "seed" in the public literature and should
not be conflated:

1. the 8-byte per-chunk literal seed above (a newLZ field);
2. the outer-PFS filesystem seed `PPRPLAIN-NOAUTH!` (a key-derivation input);
3. the encoder's match-finder / DP "seed", a parse-strategy term that has no
   representation in the bitstream.

### 3.2 Control byte and excess framing [doc]

After the seed comes a control byte. If its top two bits are `10` (i.e.
`(control & 0xC0) == 0x80`), the chunk uses **excess** framing: the low six
bits count trailing bytes that carry length-escape values. When that six-bit
value is **greater than `0x1F`** (not equal to it) one continuation byte
follows: the count becomes `low6 + continuation * 0x20`. The entropy arrays
then begin after the control byte *and* any continuation byte; the trailing
`count` bytes form a *forward-read* excess substream holding u32 values that
the packed length array escapes into when a value does not fit its small
in-band field. [verified against TABS blocks with `0xBF 0x00` framing]

Excess framing is used for long matches: the public encoder notes describe an
"excess mode for single long matches" with a control-byte high bit and a
forward excess substream, splitting several over-long matches into valid
shorter matches when necessary. [doc]

### 3.3 The four entropy arrays [doc]

The remainder of a newLZ chunk consists of four entropy-coded arrays. Each is
a standard entropy array (section 4), decoded into a bounded destination:

| # | Array | Destination bound | Role |
| --- | --- | --- | --- |
| 0 | Literals | uncompressed chunk size | literal bytes and delta bases |
| 1 | Commands | uncompressed chunk size | literal-run length, recent-offset index, match length |
| 2 | Offsets | command count | back-reference distances; a second "extra" array exists when offset scaling is not 1 |
| 3 | Packed literal/length | one quarter of the uncompressed chunk size | small u32 lengths and literal-mask data, with `0xFF` escapes into a list held in-band or in the excess substream |

The bounds are maximum sizes; a particular chunk may decode fewer entries.
The packed array's quarter-size bound reflects its role as a sparse overflow
structure rather than a per-output-byte array. [doc]

The four arrays are sometimes named *literal, command, offset, length* in
public notes and *literal, command, offset, packed literal/length* in others;
these are the same fourth array. [doc]

### 3.4 Array order and window direction [doc, open]

The arrays appear in the order literals, commands, offsets, packed
literal/length, each with its own entropy-array header. Offsets and lengths
are recovered from bitstreams read **forwards and backwards** over the same
window: one stream consumes bits from the front, the other from the back, and
the two meet somewhere in the middle. [doc] The precise starting point and
the rule that decides where the two frontiers meet are not stated in the
documentation consulted; see [Open questions](#8-open-questions).

## 4. Entropy array encoding

### 4.1 Type dispatcher [doc, phase1]

Every entropy array begins with a byte whose bits 4..6 select the codec:

| Type | Name | Status in these images |
| --- | --- | --- |
| 0 | Stored / raw | used; fully described below |
| 1 | tANS | not implemented by the public readers; reported, never guessed |
| 2 | Huffman, 2-way | used |
| 3 | RLE | not implemented by the public readers |
| 4 | Huffman, 4-way | used |
| 5 | Recursive / multi-array | not implemented by the public readers |

Bit 7 of the first byte is a form selector (short header versus long header);
bits 0..2 belong to the selected form's length fields. [doc, phase1]

### 4.2 Stored arrays (type 0) [doc, phase1]

Two header forms copy bytes verbatim:

- **Short form** — first byte has bit 7 set. The source length is 12 bits:
  `(first & 0x0F) << 8 | second_byte`. Header size: 2 bytes.
- **Long form** — first byte has bit 7 clear. A 3-byte header holds an 18-bit
  length (`bytes[0..2]` masked to `0x3FFFF`). Header size: 3 bytes.

The payload follows the header immediately. The decoded length must equal the
destination bound for the array; truncation or a size mismatch is a corrupt
block. [doc, phase1]

### 4.3 Huffman arrays (types 2 and 4) [doc, phase1]

Huffman arrays have two header forms:

| Form | Header size | Source size | Destination size |
| --- | --- | --- | --- |
| Compact | 3 bytes | 10-bit source size | 10-bit *delta* to the destination size |
| Long | 5 bytes | 18-bit source size | 18-bit destination size |

In the compact form the destination size is derived from the source size plus
the 10-bit delta. In the long form both sizes are absolute 18-bit values. The
exact bit placement of the two fields inside the 3- and 5-byte headers is not
fixed by the prose sources consulted; see [Open questions](#8-open-questions).
[doc]

Codes are canonical Huffman codes with a hard maximum code length of **11
bits**. Code lengths of 0 mean an unused symbol; code lengths above 11 or an
over-subscribed assignment are invalid. KytyPS5's Phase 1 `HuffmanDecoder`
already implements this 11-bit limit and canonical construction from explicit
code lengths, but does not yet parse the PS5 code-length table itself.
[phase1]

### 4.4 Code-length encodings: old and new [doc, open]

The code-length alphabet has two published encodings, both supported by the
public decoders:

- **Old encoding** — a run-length form: lengths are emitted as (length, run
  count) pairs.
- **New encoding** — a Golomb-Rice form followed by "fluff" and "range"
  tables that refine the Rice residuals into exact code lengths.

Which encoding a block uses is signalled in the Huffman header. The Rice
parameter, the fluff and range table contents, and the exact signal bit are
not recoverable from the legal sources consulted and are left open.
[doc, open]

### 4.5 Payload split: 2-way versus 4-way [doc]

Both Huffman types decode their payload from the two ends of the compressed
window toward one or more interior midpoints, rather than strictly front to
back:

- **Type 2 (2-way)** — one midpoint. Decoding proceeds forward from the start
  and backward from the end until the two frontiers meet at the midpoint.
- **Type 4 (4-way)** — the output is split into two halves, each with its own
  midpoint, giving four decoding frontiers and a correspondingly different
  header/payload layout.

This split is a property of the entropy array itself and is independent of the
chunk-level EvenComp split in section 2.2. [doc]

### 4.6 Types 1, 3 and 5 [doc]

tANS (1), RLE (3) and recursive/multi-array (5) arrays are rejected by the
public readers with an explicit "unsupported" report rather than being
guessed at. Real `nwonly` inner images seen in those tool chains use only
stored arrays and Huffman types 2/4; the unsupported types are reported there
too. KytyPS5's Phase 1 dispatcher follows the same rule and throws
`UnsupportedCompression` for all three. [doc, phase1]

## 5. Literal, command, offset and length semantics

### 5.1 Literal models [doc]

Two literal models are selected by the per-chunk literal-model bit:

| Bit | Model | Meaning |
| --- | --- | --- |
| clear | Raw | the decoded literal byte is written directly |
| set | Sub / delta | the decoded value is combined with a byte taken from a recent match offset before being written |

The delta source is a byte from a recently referenced offset in the output
window; it is not a constant or a global predictor. The exact rule that picks
which recent offset contributes is not documented in the legal sources
consulted. [doc, open]

### 5.2 Command packing [doc, open]

A command byte packs three fields:

1. a **literal-run length** — how many literals are emitted before the match;
2. a **recent-offset index** — selects one of a small set of recently used
   offsets;
3. a **match length** — how many bytes the following match copies.

Two values are escapes: `3` in the literal-run field and `15` in the match
length field draw the actual value from the packed literal/length array of
section 3.3 (or from the excess substream if the array escaped again).
The exact bit widths and field order inside the command byte are not stated in
the documentation consulted; see [Open questions](#8-open-questions). [doc]

### 5.3 Offset stream [doc]

Back-reference distances come from the offsets array. When offset scaling is
not 1, a second "extra" offsets array supplies the high part of each distance
(the scaled value plus the extra value form the final offset). Offsets are
read from the forward end of the shared window, while lengths are read from
the backward end. [doc]

### 5.4 Length stream [doc]

Match and literal-run lengths normally fit in the small in-band fields of the
command byte (section 5.2). Larger values are escaped: `0xFF` in the packed
array introduces a u32 value. Those u32 values are stored either in-band as
part of the packed array or in the forward excess substream selected by the
control byte in section 3.2. [doc]

### 5.5 Match semantics [doc]

A match copies bytes that have already been written into the output window,
**byte by byte** in increasing output order. Consequently a match whose source
range overlaps its destination repeats a pattern (the usual LZ77 overlap
behaviour) rather than reading stale or zero bytes. Matches may reference
across a chunk boundary when chunk 1 is not restarted, because both chunks
share one output window. [doc]

Two bounds are documented:

- a match may not start in the last 16 bytes of a chunk; match starts are
  capped at `chunkEnd - 16` and the remainder is emitted as trailing literals;
- the encoder's parse uses small minimum match lengths (public notes name
  `mml = 4/3/8` variants), but the decoder-side minimum length accepted for a
  valid stream is not stated explicitly in the sources consulted.

A public encoder-side rule (not a decoder requirement) keeps a compressed
block only when `comp <= (uncomp * 15) >> 4`, i.e. at least 6.25 % smaller than
the stored form; incompressible chunks fall back to verbatim copies. [doc]

## 6. Documented encoder-side context (not decoder requirements)

These are facts about the encoders that produce these streams, recorded
because they explain otherwise puzzling field values. They are not conditions
a decoder must enforce.

- Huffman arrays are emitted as type-2 arrays for each of the four streams,
  with a "three-stream split" in the public encoder, and fall back to raw when
  the Huffman form is not smaller. The meaning of "three-stream split" relative
  to the four logical arrays is not defined in the prose source. [doc, open]
- The offset array is written in "single-table offset mode" by that encoder.
  [doc, open]
- Compression is beneficial only under the `comp <= (uncomp * 15) >> 4` rule
  above; the same rule explains why keystone/executable modules appear stored.
  [doc]
- The inner block format uses a 16-byte PFSv3 boundary table, even/odd chunks
  of up to 128 KiB, optional shuffle, and header-stripped Kraken blocks.
  [doc]

## 7. KytyPS5 status snapshot

`src/common/pkg/krakenDecoder.h` recognizes the three inner-block kinds.
Stored and sparse blocks are handled; Kraken blocks are recognized from NAPS
flags and EvenComp but terminate with `PkgError::UnsupportedCompression`.
Phase 1 primitives exist for LSB-first forward/backward bit readers, canonical
Huffman with an 11-bit limit, and the entropy-array dispatcher (stored forms
decoded, Huffman headers bounds-checked then deferred, types 1/3/5 rejected).
This document deliberately stops at format facts; no chunk/newLZ decoder, PS5
code-length table reader or payload reconstruction is specified here at an
implementable level. [phase1]

## 8. Open questions

Everything in this section is **not verifiable from the legal sources
consulted** (public prose documentation, already-documented header comments,
Phase 1 original primitives and the first 64 MiB of the supplied ROMs). They
are explicitly excluded from the factual specification above and must be
settled from a clean-room source before any implementation is considered.

1. **Byte-level validation.** No Kraken block was located in the first 64 MiB
   of the supplied ROMs. Can a NAPS/CblockInfo table and its Kraken payload be
   extracted from a supplied debug package to confirm any field below directly?
2. **Flag composition.** Confirm that `kde_predictor | (shuffle_idx << 4)` maps
   exactly to the five documented bits, that bits `0x04`/`0x80` are truly
   unused, and whether a chunk-0 restart bit has any meaning.
3. **Restart output placement.** Does a restarted chunk 1 decode into output
   position 0 of a fresh window, into the second 128 KiB slot of the same
   logical block, or into a separate buffer that is appended? The public notes
   state "output position 0" but not the final placement in the 256 KiB block.
4. **EvenComp edge cases.** Behaviour when EvenComp is 0, when it equals the
   whole stored size, and when the second chunk's uncompressed size is 0.
5. **Seed width.** Confirm the 8-byte seed is fixed for both chunk 0 and a
   restarted chunk 1, and whether a bare entropy-array chunk has a seed at all.
6. **Excess count encoding.** Exact continuation rule for a low-six-bit count
   of `0x1F`, maximum supported count, and how the excess u32 values are
   framed on the wire.
7. **Array ordering.** Confirm the on-wire order of the four arrays and where
   the forward/backward window frontiers start for a first versus a restarted
   chunk.
8. **Huffman header bit placement.** Exact placement of the 10-bit source /
   10-bit delta fields in the 3-byte header and the 18-bit fields in the
   5-byte header; which first-byte bit selects short versus long.
9. **Old/new code-length encodings.** Rice parameter selection, fluff and range
   table contents, alphabet size, and the header bit that selects the encoding.
10. **2-way/4-way split.** Exact midpoint computation, whether a 4-way array
    has two independent code-length tables, and how the four frontiers are
    bounded.
11. **Command byte layout.** Bit widths and order of literal-run length,
    recent-offset index and match length; the size of the recent-offset
    window; and how escape values `3` and `15` are distinguished from literal
    values.
12. **Literal delta model.** Which recent offset supplies the byte added by a
    sub/delta literal and how that offset is updated.
13. **Offset scaling.** Values the scaling factor may take, the exact "extra"
    array combination rule, and the recent-offset index baseline.
14. **Match limits.** Decoder-side minimum match length, maximum match length
    before an excess escape, and confirmation of the `chunkEnd - 16` boundary.
15. **tANS/RLE/recursive.** The public readers reject types 1/3/5; whether any
    real `nwonly` image uses them, and their header layouts, is unknown.
16. **"Three-stream split" and "single-table offset mode."** What the public
    encoder notes mean by these terms for a four-array stream.
17. **Shuffle.** Whether `shuffle_idx` affects Kraken decoding itself or only
    the outer block placement, and the meaning of values beyond the three
    flag bits.

## 9. Verification summary

- No GPL-3.0 implementation body was read for this work. Format statements
  come from public prose documentation, already-documented header comments,
  KytyPS5's own Phase 1 primitives, and header-level inspection of the two
  supplied ROMs.
- No decoder code was written, no file under `src/common/pkg/kraken/*.cpp` or
  `*.h` was modified, and no block was decoded.
- Only `docs/pkg-kraken-format.md` and the references section of
  `src/common/pkg/krakenProvenance.md` were changed by this research track.

## 10. ROM byte inspection — TABS smallest Kraken payload [ROM]

This section records a **byte-level observation only**, added after sections 0–9
were written. All statements in it are tagged **[ROM]**: they were obtained by
read-only, positional Python reads of the supplied ROM. The repository's own
read-only block lister (`tools/kyty-pkg-dump-blocks.py`) was used solely to
locate the descriptor; **no payload byte was decoded**, no entropy array,
code-length table or match was interpreted, and nothing was written to disk.

**Method [ROM].** A tested FPKG (title identifiers are not reproduced here).
The lister reports 19,852 logical blocks, of which 18,503 are classified as
Kraken. Sorting the
Kraken descriptors by stored size, the smallest is `comp = 16` bytes; 149
descriptors tie at that size. The first one was selected.

**Selected descriptor [ROM].**

| Property | Observed value |
| --- | --- |
| Logical offset | `0x7cd46609` |
| On-disk offset in `pfs_image.dat` | `0x21828917` |
| Stored size (`comp`, derived from successive `coffsetMod` values) | `16` (`0x10`) |
| EvenComp (`clen_even_minus_1 + 1`) | `8` (`0x08`) — an 8 + 8 byte split |
| Uncompressed size (`uncomp`) | `262144` (`0x40000`) |
| `flags` = `kde_predictor | (shuffle_idx << 4)` | `0x04` (`kde_predictor = 4`, `shuffle_idx = 0`) |
| Package-file byte offset of payload | `0x21838917` |

The package offset was obtained by translating the inner-image offset through
the outer PFS block list of `pfs_image.dat` (outer block size `0x10000`, inner
block index 8578, within-block offset `0x8917`). The 64-byte read stays inside
one 64 KiB outer block. [ROM]

**`CblockInfo` record [ROM].** The matching record is at
`naps_pkg_layout.dat` offset `0x367d0`, table index 7375. Its raw 9 bytes are:

```
00 eb 02 44 d8 01 00 84 1d
```

Little-endian low word `0x840001d84402eb00`, high byte `0x1d`. Using only the
field extraction already present in the repo lister (not a payload decode):
`coffsetMod = 0x2eb00`, `isRunBase = false`, `clenEvenMinus1 = 7`,
`kdePredictor = 4`, `shuffleIdx = 0`. Hence `EvenComp = 7 + 1 = 8` and
`flags = 4 | (0 << 4) = 0x4`. **The documented Kraken marker (bit 1 of
`kde_predictor`) is not set in this record**; the lister classified the block as
Kraken because its stored length differs from its uncompressed length
(`16 != 262144`). [ROM]

**First 64 payload bytes [ROM].** Read at package offset `0x21838917`; the
declared 16-byte payload occupies offsets `0x00`–`0x0F`, the remainder is
neighbouring data in the same outer block:

```
0000  27 ff fc 00 03 00 40 00 27 ff fc 00 03 00 40 00
0010  00 00 00 00 00 00 00 00 8b 20 28 c4 09 3f 48 08
0020  0a c3 0a a8 f9 8b aa b4 dd 17 71 04 49 99 27 26
0030  4f 95 6e 42 ad 56 ad 6a 32 aa b5 a8 bb 69 fa 4c
```

**Observed properties of those bytes [ROM].**

- The 8-byte sequence `27 ff fc 00 03 00 40 00` occurs twice back-to-back and
  exactly fills the declared 16-byte stored payload.
- Bytes `0x10`–`0x17` are eight `00` bytes and lie beyond the declared `comp`
  size.
- Bytes `0x18`–`0x3f` are non-zero and were not interpreted in any way.
- No magic, length field, entropy-array type or flag byte was identified in
  these bytes; no bit layout is inferred from them here.

Every byte and size in this section is an observation only. Interpretation is
deferred to [Open questions](#11-open-questions-raised-by-the-rom-inspection).

## 11. Open questions raised by the ROM inspection [open]

These questions are **not answered** by the observation above or by the legal
sources listed in section 0. They are not assertions about the format and must
not be treated as bit-level facts.

1. **Block kind.** Is this genuinely a Kraken/newLZ payload? `kde_predictor = 4`
   does not carry the documented Kraken bit (bit 1); the lister classified it
   solely because `comp != uncomp`.
2. **Chunk flags.** With `flags = 0x04`, the documented per-chunk bits
   `0x01`/`0x02` and `0x10`/`0x20` are all clear, which would make both the
   8-byte even chunk and the 8-byte remainder bare entropy arrays rather than
   newLZ chunks. Is that what happens, or does `kde_predictor = 4` select a
   different path that ignores those flags?
3. **Repeated 8-byte pattern.** Why is `27 ff fc 00 03 00 40 00` present twice?
   Is one copy the documented 8-byte literal seed and the other a separate
   chunk, or a stored/short form unrelated to the seed? No interpretation is
   asserted here.
4. **149-way tie.** Many descriptors share `comp = 16`, `flags = 0x04` and
   `evenComp = 8`, and some share the same on-disk offset. Does a NAPS run base
   deduplicate identical payloads, or do distinct blocks really encode the same
   16 bytes?
5. **Bytes past `comp`.** Do the eight zero bytes at `0x10`–`0x17` belong to the
   next block or to padding, or is `comp` as derived by the lister incomplete?
6. **Raw record bit placement.** The 9-byte record was decoded with the
   lister's existing field masks; bits 38–54, 56–58 and 59–62 should be
   confirmed against a clean-room specification before the derived sizes and
   flags are treated as authoritative.
7. **EvenComp edge.** `EvenComp = 8` is exactly half the stored size. Confirm
   that chunk 0 is the first 8 bytes and chunk 1 the next 8, and whether an
   8-byte chunk can contain any valid entropy-array header.
8. **Selection scope.** Only the TABS package's smallest *Kraken-classified*
   payload was inspected. The one 10-byte block reported by the lister that is
   not classified Kraken, and another test package, were not byte-inspected; a
   wider comparison could change what "smallest" means.

No GPL-3.0 implementation body was read to produce this section, and no bit
layout beyond the facts already stated in sections 0–9 is asserted.
