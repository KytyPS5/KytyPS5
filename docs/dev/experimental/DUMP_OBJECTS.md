# Dump heap object / pointer / shader correlation (Workstream K4)

> Derived facts only. Source dump is private/read-only
> (`/mnt/hdd/ps5_dump_gta`, 12,755 files, ~13 GiB); nothing from the dump
> except VAs, counts and short fingerprints below is reproduced here.
> Scanners were streaming/bounded (scripts `k4_scan.py`, `k4_supp.py`,
> run from `/tmp/opencode/`, not committed). Not committed/pushed.

## Provenance / discrepancy note

- The task references branch `experimental/rage-native-backend` and
  `DUMP_CAPTURE_PLAN.md` + `INTERCEPTION_MAP.md` (+ `PRECOOK_INTERNALS.md`
  for §3). **None of these exist in this checkout**: branches present are
  `ps5-pkg-streaming` (checked out), `main`, `build-compatibility-fixes`,
  `backup/full-tree`; no `docs/dev/` tree existed before K3/K4 documents
  were added under `KytyPS5/docs/dev/experimental/`. This report therefore
  uses the dump filename inventory itself (VA ranges are encoded in every
  filename) and an empirically inferred seed-store format (§3). Treat
  cross-references to the missing plan/map documents as unverified.
- K3 evidence used in §4 was verified locally in
  `docs/dev/experimental/DUMP_AGC_CALLSITES.md`.

## 0. Methods and bounds

| Item | Bound used |
|---|---|
| Large anon (`*_p3_anon.bin` > 64 MiB: `0628,0630,0631,0632`) | first 64 MiB window each (256 MiB total) |
| Small anon ≤ 64 MiB (`0629,0633,0634`) + tiny `p3_anon_*` files | whole file |
| `__aux_` files | pool = files ≤ 2 MiB (11,520 of 12,181; the 661 files > 2 MiB excluded entirely); systematic stride-48 sample sorted by VA → 240 files |
| Total sampled | 253 files, 448,806,912 B (428.0 MiB), 56,100,864 aligned qwords |
| Chunking | 4 MiB `mmap` slices, numpy `<u8` views; only 8-byte-aligned qword positions tested |
| Vtable neighbourhood | bounded random reads (±128 B) from the 7 executable-image files via VA→file index |
| Shader store | never loaded whole; records parsed by offset/skipping, frames decompressed individually |

One file fell outside the main pass and was checked separately:
`0019_…_p1_anon_000800519b13.bin` (16 KiB, 8 exec-range qwords, 0 AGC-range
qwords) — immaterial to all totals below (8 of 675,536).

Per-kind density in the sample:

| kind | files | window MiB | exec-range qwords | exec % of qwords | nonzero % |
|---|---|---|---|---|---|
| anon_large (64 MiB windows) | 4 | 256.0 | 551,803 | 1.64 % | 36.0 % |
| anon_small (whole) | 9 | 64.2 | 55,339 | 0.66 % | 40.7 % |
| aux_stride48 | 240 | 107.8 | 68,394 | 0.48 % | 86.2 % |

Note `0631` (475 MiB file): its first 64 MiB window contains exactly
**1 nonzero qword** — the sampled window is effectively empty, so it
contributes nothing; whatever lives in `0631` is past offset 64 MiB.

## 1. Vtable-pointer scan

Qwords (8-aligned positions only) with value in the executable image
`0x400000–0xEBC8000`: **675,536 hits, 238,281 distinct targets**.
Target-alignment distribution (weighted by hits): 68.4 % are 8-byte
aligned; modulo-8 residues 1–7 account for the remaining 211,313 hits,
concentrated in dense binary data (texture/shader-like aux content) and
treated as coincidental data patterns, not pointers.

### 1.1 Discriminator

A high reference count alone does **not** imply a vtable: the counter
mixes (a) pointers *to tables* in the image's data segments and
(b) pointers *to functions* in the RX text segment (`p5`,
`0x400000–0x936C000`), plus (c) coincidental bit patterns. These were
separated by reading the target neighbourhood in the image files:
for each of the top-60 targets, how many of the following 16 qwords are
text-segment (`p5`) pointers?

- **31 of the top 60** have ≥ 8 of the next 16 entries pointing into
  `p5` text, are 8-aligned, and sit in the `p1` image segment
  (`0xA2CC000–0xA7F0000`, rodata/relro):
  **vtable-like function-pointer tables — confidence medium-high for
  "pointer table", medium for strict C++-vtable semantics** (see caveat).
- 24 of the top 60 have 0 code entries following: the target is a
  function address in `p5` (referenced as a callback/method field
  inside replicated heap structs) or a data pattern — **not a vtable**.

### 1.2 Top candidate tables (vtable-like)

`code16` = # of next 16 qwords at target pointing into `p5` text.
Referrers are heap object VAs (first few, from a second bounded pass
for the top 20). Counting is over the sampled windows only.

| target VA (table) | refs | code16 | seg | sample referencing object VAs |
|---|---:|---:|---|---|
| `0xA691370` | 44,701 | 13 | p1 | `0x1000258950, 0x1000258990, 0x10002589a0` |
| `0xA7DEFC8` | 29,968 | 13 | p1 | `0x1115D39078, 0x1115D39098, 0x1115D390B8` |
| `0xA7B8CD0` | 19,536 | 10 | p1 | `0x1000940880, 0x1000940900, 0x1000940980` |
| `0xA692380` | 14,194 | 13 | p1 | `0x1000258930, 0x1000258970, 0x1000258A80` |
| `0xA6923D0` | 11,331 | 13 | p1 | `0x1000258940, 0x1000258960, 0x1000258980` |
| `0xA6AD150` | 10,625 | 13 | p1 | `0xF000120308, 0xF00021C288, 0xF00021C2F8` |
| `0xA7E9708` | 7,098 | 16 | p1 | `0x1115BB8BC0, 0x1115BB8BE0, 0x1115BB8C00` |
| `0xA7DC9A0` | 6,908 | 11 | p1 | `0x1000259F80, 0x100025ABE0, 0x100025B2F0` |
| `0xA798910` | 6,367 | 10 | p1 | `0x800130DF010, 0x800130DF060, 0x800130DF0B0` |
| `0xA6913C0` | 5,330 | 13 | p1 | `0x10002894C0, 0x10002894E0, 0x1000289500` |
| `0xA7E9648` | 3,754 | 16 | p1 | `0x1115D381B0, 0x1115D385D0, 0x1115D38750` |

Further candidates with code16 ≥ 8 in the top 60: `0xA6DD2A0` (3,207),
`0xA7E8FC8` (3,207), `0xA7988D0` (2,840), `0xA798890` (2,725),
`0xA7E2C00` (2,655), `0xA698F60` (2,572), `0xA692420` (2,266),
`0xA691410` (2,009), `0xA79D580` (1,984), `0xA7DCA00` (1,628), plus
~11 more below 1,600 refs.

Structural observations (derived, bounded):

- The top tables' referrers cluster tightly (e.g. `0xA691370`,
  `0xA692380`, `0xA6923D0` are all referenced from the
  `0x10002589xx–0x1000258Axx` block in `0628`, at 0x10-strided slots) —
  consistent with arrays of small heap objects whose first field is the
  table pointer, not scattered unrelated references.
- For almost all p1 candidates the two qwords *preceding* the target
  are both zero. In a strict Itanium layout those slots would be
  offset-to-top (0 is plausible for a primary vtable) and RTTI pointer
  (0 is not). This weakens a literal "C++ vtable" reading: these may be
  interface/task function tables stored without an RTTI header, or the
  referenced address is the table base rather than `vtable+16`.
  **Confidence: high that these are real pointer tables dereferenced
  from heap objects; medium that each is a polymorphic vtable.**
- The largest `p5`-segment targets are *not* tables despite huge
  counts, e.g. `0x4012D0` (21,742 refs, all in anon_large; referrers at
  consecutive 8-byte slots `0x1000246160, 0x1000246168, …`) and
  `0x3C003C0` (21,847 refs, all in aux sample) — replicated struct
  fields holding a function address, or repeated data constants.
  Neighbourhood code16 = 0 for all of these.
- Three `p3`-segment targets (`0xEB6C690`, `0xEB6BD00`, `0xA6AD150`'s
  neighbours `0xEB6C1C8`, …) each have ~10.6–10.8k refs, **all from the
  single `0633` anon file** (`0xF000000000`), in paired slots
  (`…BD00` at `0xF000120300`, `…D150` at `0xF000120308`, i.e. adjacent
  fields of one struct type). Their target neighbourhoods contain
  image pointers but **zero** text pointers (code16 = 0, image16 = 6–7)
  and are preceded by small integers (1/2/3) — descriptor-like data
  structures in the rw segment, not vtables.

Runs of ≥ 8 consecutive exec-range qwords (candidate pointer arrays /
object-graph adjacency blocks) in the heap sample: **3,092 runs**,
694 of them ≥ 64 entries (bucket capped at 64). Earliest clusters are
in `0628` around `0x1000227AB0–0x100025AE30` (run lengths 8–230 in the
first samples). This is consistent with the table-referrer clusters
above: dense regions of small objects with pointer-heavy first fields.

## 2. Shader correlation

### 2.1 Seed-store format (inferred, since `PRECOOK_INTERNALS.md` is absent)

`/mnt/hdd/anykyty-test/…/PPSA38500_01.002.001.code` (119,879,916 B)
begins with magic `KTYCODE1`, then records of:

```
u64 record_id | u32 n_words | u32 comp_len | zstd frame (comp_len bytes)
```

Validated on 24 records (12 sequential + 12 at 1/12-file fractions):
decompressed length always equals `n_words × 4`. No record was read by
loading the file; frames were located by offset/skipping or by syncing
to the next zstd magic, and decompressed one at a time.

### 2.2 Byte-pattern search in sampled dump windows — negative

- v1: first 12 records (decompressed 32–256 B — mostly tiny helper
  shaders) searched as 64 B-labelled and 32 B patterns (effective
  length = min(label, decompressed size)): 24 searches, **0 hits**.
- v2: 12 records sampled across the whole store (decompressed
  192 B–97,392 B), 59 patterns (32 B windows at decompressed offsets
  0/32/64/128/256, plus whole-code pattern when ≤ 64 B):
  **0 hits** in any sampled window.

Record fingerprints (seed-store record IDs are identifiers, cf. the
emulator's `hash=0x…` logging; pattern bytes themselves are not
reproduced — `pfx` = SHA-256 of decompressed prefix, truncated):

| frac | rec id (hex, file order) | decomp B | pfx16 |
|---|---|---:|---|
| 0/12 | `ac9ec18d5eb18afd` | 192 | `ec54634729cf909a` |
| 1/12 | `265dd281cf70a3e3` | 20,992 | `259e563be533847a` |
| 2/12 | `f4c7ddcf567250d4` | 2,864 | `06ff4ab5a72e0409` |
| 3/12 | `513e493a999c1a3a` | 10,224 | `195c589ffcebdb69` |
| 4/12 | `b13012252449f4ae` | 38,384 | `034057299e80f896` |
| 5/12 | `4d0155d49d59d6d4` | 7,152 | `5cea62ffd306bde5` |
| 6/12 | `58a3a0b5be7b5962` | 23,216 | `b4fd40c53f38367f` |
| 7/12 | `5b765b64f52639eb` | 40,704 | `f6e8f4b4d9ccfff4` |
| 8/12 | `9a414ba581230893` | 13,120 | `b86567d36412a3b6` |
| 9/12 | `eba6bc3bc4ce6629` | 14,848 | `415f6b5f52972cf9` |
| 10/12 | `220e80cda1e243db` | 80,384 | `1a7bfe0aa9977ecf` |
| 11/12 | `1f0ee1ca781f4a6d` | 97,392 | `d7879e32b5a33b7d` |

**Conclusion (high confidence within bounds): guest shader bytecode
from this store does not occur verbatim — neither at code start nor at
internal offsets — anywhere in the sampled heap windows.** Remaining
possibilities, in likely order: (1) shader code lives in the unsampled
tails of the large anon files (~5 GiB excluded) or in the 661 aux
files > 2 MiB; (2) it lives in named non-anon/aux families (out of this
workstream's scope); (3) the dump's copies carry a prepended header
*and* are not byte-identical internally (less likely given internal
windows also missed). Fallback pointer evidence (§3) shows the aux
range is heavily pointed at from anon heap, so aux/direct memory
remains the plausible shader residence — but byte correlation cannot
confirm any specific shader.

## 3. Descriptor / resource pointers

Qword values falling in each VA bin (sample total 56,100,864 qwords;
wide bins inevitably catch coincidental data matches in dense binary
regions — treat singletons cautiously, runs ≥ 8 as stronger evidence):

| bin | total | per 1M qwords | runs ≥ 8 | runs ≥ 64 |
|---|---:|---:|---:|---:|
| anon heap `0x1000000000–0x1153A00000` | 1,149,499 | 20,490 | 5,706 | 250 |
| syslib `0x800000000–0x8020000000` | 1,573,576 | 28,049 | — (not tracked) | — |
| aux `0x80000000000–0x80616D30000` | 205,776 | 3,668 | 1,602 | 100 |
| anonF `0xF000000000–0xFA01400000` | 86,808 | 1,547 | — | — |
| stack/TLS `0x6FF800000–0x7F0000000` | 31,341 | 559 | — | — |
| `>>40 == 0xFB` | 1,566 | 28 | 0 tracked | — |
| `0xFB000000000–0xFC000000000` ("fb12") | 495 | 9 | 1 | 0 |
| `>>32 == 0xFB` | 214 | 4 | — | — |

Reading:

- **Aux-range pointers are abundant and clustered**: 205,776 hits,
  1,602 runs of ≥ 8 consecutive aux-range qwords (100 runs ≥ 64).
  Anon heap (`0628`, `0632`) holds most of them (91,843 of 205,776 in
  anon_large windows; aux sample itself holds 69,048). These runs are
  the strongest descriptor/resource-array candidates in the sample —
  consistent with descriptor tables referencing GPU/direct-memory
  (aux) resources. **Confidence: medium-high for "pointer arrays into
  aux"; low for any specific descriptor semantics.**
- **No credible `0xFB…` GPU-VA population exists in the sample** under
  any of the three mask readings tried (`>>40`, `>>32`, fb12): counts
  are 9–28 per million qwords, and there is exactly **one** fb12 run
  ≥ 8 (`0628` at `0x1001AEF4B0`, length 8). The `>>40 == 0xFB` hits are
  concentrated in the first 64 MiB of `0628` (1,335 of 1,566), which
  given that region's density (40 % nonzero, pointer-graph-rich) is
  more plausibly coincidental data than a GPU-VA descriptor block.
  If PS5 GPU VAs use an `0xFB…` encoding, they are not stored as plain
  qwords in these heap windows. **Confidence: medium-high (negative,
  within sample).**
- The huge syslib-bin count (28,049/Mq) is a range-coincidence
  artefact: the bin spans 512 MiB of VA space and dense float/texture
  data produces many values there by chance. It should not be read as
  1.57M real system-library pointers (contrast §4, where the narrow
  AGC ranges show near-zero counts).

## 4. AGC-boundary references (K3 ranges, targeted re-scan)

Same sampled windows, qword values in the K3 ranges
(`DUMP_AGC_CALLSITES.md` §1–2: PLT stubs `0x9368D50–0x9369280`,
GOT `0xA7EB460–0xA7EB6F8`, libSceAgc `0x800588000–0x8005D0000`,
libSceAgcDriver `0x800564000–0x800588000`):

| range | qword hits | distinct targets |
|---|---:|---:|
| libSceAgc `0x800588000–0x8005D0000` | 136 | 4 |
| libSceAgcDriver `0x800564000–0x800588000` | 4 | 3 |
| PLT stubs `0x9368D50–0x9369280` | 0 | 0 |
| GOT slots `0xA7EB460–0xA7EB6F8` | 0 | 0 |

- K3's top AGC targets `0x80058A650` (324 callers), `0x80058A820` (193),
  `0x80058A480` (145), `0x8005943F0` (130), `0x800594E20` (130):
  **0 qword references each** in the sampled heap.
- The entire libSceAgc-range population is one repeated value
  `0x80058A71D` ×128, all from `0629`, at struct-strided referrers
  (`0x104AF4C8E8, 0x104AF4D3A8, …`). Its target is **not 8-byte
  aligned** (…`71D`), so it cannot be a function/table pointer — it is
  an embedded data constant that happens to fall in the AGC text
  range. The remaining AGC-range values (×3, ×3, ×2) and driver values
  (`0x800570000` ×2, `0x800574D00`, `0x800564022`) are isolated and
  likewise unaligned/round — no credible boundary references.
  Per-kind split: AGC-range hits 131 anon_small / 3 anon_large / 2 aux;
  driver hits 3 / 1.

**Conclusion (high confidence within sample): the sampled heap
contains no qword references to libSceAgc/libSceAgcDriver entry
points, PLT stubs, or GOT slots.** This matches K3's mechanism: the
guest reaches AGC via `call rel32` → PLT stub → `jmp *GOT` in the
image, so heap objects hold *resource* pointers (§3), never AGC code
addresses. Any future "heap object → AGC call" correlation must go
through image-resident objects/GOT, not heap qwords.

## 5. Confidence summary & limitations

| Claim | Confidence |
|---|---|
| Counts/distinct targets within sampled windows; alignment stats | High (exact enumeration of the stated sample) |
| Top p1 targets are real function-pointer tables referenced by clustered heap objects | High |
| Those tables are C++ vtables (vs task/interface tables) | Medium (zero RTTI slot at −8) |
| `p5`-segment high-count targets are function fields/data, not tables | High (neighbourhood test) |
| Shader bytecode (seed store) absent verbatim from sampled windows | High (83 pattern searches, 0 hits) |
| Shader residence elsewhere (unsampled tails / aux > 2 MiB / named regions) | Low — untested, would need a separate bounded pass |
| Aux-range runs ≥ 8 are descriptor/resource pointer arrays | Medium-high |
| `0xFB…` GPU VAs absent as plain qwords in sample | Medium-high (3 mask readings) |
| No AGC/PLT/GOT qword references in sampled heap | High (targeted exact scan; independent 4 MiB spot-check agreed) |

Limitations: (1) single snapshot — object lifetimes/ordering unknown;
(2) 64 MiB heads + stride-48 aux sampling can miss small populations
(e.g. a table referenced only in unsampled tails); (3) wide VA bins
admit coincidental matches — only runs and neighbourhood tests were
treated as strong evidence; (4) run samples were capped at 200 (stored
in scan order), so cluster locations cited are from the earliest files
scanned (`0628` first), not a global density map; (5) the missing
`DUMP_CAPTURE_PLAN.md`/`INTERCEPTION_MAP.md` may define sampling or
region semantics that differ from the filename-derived inventory used
here.
