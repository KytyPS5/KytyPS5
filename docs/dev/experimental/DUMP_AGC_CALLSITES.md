# DUMP AGC call-site recovery (Workstream K3)

> Derived facts only. Source dump is private/read-only
> (`/mnt/hdd/ps5_dump_gta`); nothing from the dump except the VAs, counts
> and short byte-pattern classifications below is reproduced here.
> Scanner: `tools/rage-native/scan_agc_callsites.py` (streaming, bounded;
> stdlib-only, numpy used opportunistically if present).
> Not committed/pushed by this workstream.

## Hypotheses checked

- **H1 (task assumption): guest calls into `libSceAgc` via PLT/import
  stubs in the executable, reached by `call rel32`.** — **Confirmed.**
- **H2: stubs use `jmp *rip+rel` to a GOT/IAT slot, `movabs; jmp/call rax`,
  or direct `FF 15` call-through-GOT.** — Only the first form exists
  (84 stubs; the other two forms occur 0 times for AGC targets).
- **H3: stub targets can be named via the emulator export list
  (NIDs) or SPRX-side tables/strings in the dump.** — **Not identifiable**
  for exact names (see §5); family-level pattern identification only.

## 1. Segments parsed

All files are raw loaded memory images, not ELF files: first bytes are
`0xCC` padding (text segments) or data, never `\x7fELF`. VA = segment
base (from filename) + file offset; file sizes match VA spans exactly.

| module | segments | VA range | contiguous |
|---|---|---|---|
| executable | 7 (`0000`–`0006`) | `0x400000`–`0xEBC8000` | yes |
| `libSceAgc.sprx` | 6 (`0278`–`0283`) | `0x800588000`–`0x8005D0000` | yes |
| `libSceAgcDriver.sprx` | 4 (`0274`–`0277`) | `0x800564000`–`0x800588000` | yes |

Executable text is segment `0000` (`0x400000`–`0x936C000`, `p5`/RX,
0x8F6C000 bytes). The remaining executable segments (`p1` rodata / `p3`
rw-data) were scanned for the GOT/IAT. SPRX text segments are the `p5`
first segment of each module (`0x800588000`/`0x800564000`).

## 2. Import-stub (PLT) recovery

Inter-module `rel32` cannot reach the SPRX range from most of the
executable (distance > 2 GiB for low VAs), and indeed no `movabs`
materialisation of AGC addresses exists. The guest uses a classic PLT:

- **GOT/IAT block:** 84 consecutive 8-byte slots at
  `0xA7EB460`–`0xA7EB6F8` (single page `0xA7EB000`, in executable
  segment `0002`), each holding a resolved SPRX VA. Split by module:
  **78 `libSceAgc` + 6 `libSceAgcDriver`** (Driver slots are
  interleaved at PLT positions 4, 5, 20, 21, 22, 23).
- **Stub cluster:** 84 stubs, 16-byte stride, at
  `0x9368D50`–`0x9369280` (last 0x400 bytes of the text segment;
  pages `0x9368000`/`0x9369000`, 43 + 41 stubs). This is a contiguous
  sub-range of the executable's full PLT (non-AGC stubs precede it
  immediately, with lower resolver indices).
- **Stub encoding (16 B):** `FF 25 disp32` (`jmp *GOT[rip+disp]`),
  `68 imm32` (`push <index>`, indices 646–729 in stub order),
  `E9 rel32` (`jmp 0x93664E0`, the common PLT resolver; identical for
  all 84 stubs).

## 3. Direct call sites (`call rel32` → stub)

Streaming scan of the 144 MiB text segment for `E8 rel32` whose target
is one of the 84 stub VAs (the text segment contains 1,557,265 `0xE8`
bytes total; a random displacement would hit one of the 84 specific
stub VAs with probability ≈ 84/2³² per byte, i.e. ≈0.03 expected false
positives under a uniform model — spot-checked call sites also decode
as aligned `call` instructions under Capstone):

- **Total AGC call sites: 2,403** (`E8`), reaching **83 of 84** stubs.
  By module: `libSceAgc` **2,332**, `libSceAgcDriver` **71**.
- Supplementary `E9 jmp rel32` to stubs: **7 sites / 6 stubs**
  (`0xD20C94`→`0x9368F30`, `0x1D85018`→`0x9369170`,
  `0x93251C4`→`0x9368FA0`, `0xD23DC5`+`0x8935B14`→`0x9369120`,
  `0x700305`→`0x9369140`, `0x891D9EA`→`0x9369060`).
- Direct `FF 15` call-through-GOT to AGC slots: **0**.
  `mov rax, imm64` (into AGC range) + indirect call/jmp: **0**.
- Only stub with zero `E8` calls: `0x9369060` → SPRX `0x8005952A0`
  (a `return 8` constant stub; it does have the one `E9` site above).

Counts are static sites in this one loaded image (fixed VAs), not
dynamic execution counts. The scan is byte-pattern based, not
CFG/disassembly based; see caveats in §6.

### Top 30 targets by call-site count

| rank | stub VA | GOT VA | SPRX target | mod | E8 sites | example caller VAs | SPRX pattern |
|---|---|---|---|---|---|---|---|
| 1 | `0x9368f60` | `0xa7eb568` | `0x80058a650` | Agc | 324 | `0x412d6e`, `0x412e8c`, `0x412f5e`, `0x41307c`, `0x413155` | substantial_function |
| 2 | `0x9368f70` | `0xa7eb570` | `0x80058a820` | Agc | 193 | `0x4381bb`, `0x595a04`, `0xf76937`, `0x2c6ef0e`, `0x2c6f14e` | large_or_no_int3_run_in_2048B |
| 3 | `0x9368f40` | `0xa7eb558` | `0x80058a480` | Agc | 145 | `0x422fd5`, `0x42331b`, `0x4a85df`, `0x4a8d2c`, `0x4acefc` | substantial_function |
| 4 | `0x9368dc0` | `0xa7eb498` | `0x8005943f0` | Agc | 130 | `0x411fe6`, `0x412650`, `0x4138f9`, `0x413c94`, `0x413ca6` | invalid_packet_0x8a6c000c_family |
| 5 | `0x9368f80` | `0xa7eb578` | `0x800594e20` | Agc | 130 | `0x411df0`, `0x41245c`, `0x4128c5`, `0x413421`, `0x413641` | lea_ret_arg_times_4 |
| 6 | `0x93690a0` | `0xa7eb608` | `0x80058c130` | Agc | 120 | `0x411f37`, `0x4125a0`, `0x4129fc`, `0x41376f`, `0x41382d` | substantial_function |
| 7 | `0x9368e40` | `0xa7eb4d8` | `0x800594810` | Agc | 117 | `0x414306`, `0x41430d`, `0x414338`, `0x414387`, `0x41438e` | xor_eax_byte_write_ret |
| 8 | `0x9369090` | `0xa7eb600` | `0x80058c080` | Agc | 114 | `0x411eb1`, `0x412526`, `0x412989`, `0x4134db`, `0x4136fb` | substantial_function |
| 9 | `0x9368e10` | `0xa7eb4c0` | `0x800594660` | Agc | 106 | `0x4142d4`, `0x4142f8`, `0x41432a`, `0x414355`, `0x414379` | invalid_packet_0x8a6c000c_family |
| 10 | `0x9368f30` | `0xa7eb550` | `0x80058a160` | Agc | 88 | `0x4382e7`, `0x438443`, `0x44098a`, `0x453aa9`, `0x4a66c0` | substantial_function |
| 11 | `0x93690d0` | `0xa7eb620` | `0x80058c7a0` | Agc | 81 | `0x428928`, `0x42bd9b`, `0x42bde6`, `0x42ee8b`, `0x42eed6` | substantial_function |
| 12 | `0x9368ee0` | `0xa7eb528` | `0x8005967e0` | Agc | 69 | `0x401394`, `0x4013c4`, `0x401405`, `0x40142e`, `0x40145b` | patch_desc_magic_check_1234 |
| 13 | `0x9368ea0` | `0xa7eb508` | `0x80056b2e0` | AgcDriver | 63 | `0x401faf`, `0x401fd9`, `0x402003`, `0x40202d`, `0x402057` | const_ret(0x8a6c9018) |
| 14 | `0x9369170` | `0xa7eb670` | `0x80058d730` | Agc | 58 | `0x422f50`, `0x422f93`, `0x4232a0`, `0x427628`, `0x42b5e6` | large_or_no_int3_run_in_2048B |
| 15 | `0x9369180` | `0xa7eb678` | `0x80058e290` | Agc | 53 | `0x411705`, `0x414774`, `0x46b933`, `0x471ae1`, `0x49d602` | substantial_function |
| 16 | `0x9369070` | `0xa7eb5f0` | `0x80058b490` | Agc | 49 | `0x423127`, `0x42326b`, `0x42358a`, `0x42364a`, `0x431959` | substantial_function |
| 17 | `0x9368ff0` | `0xa7eb5b0` | `0x800588e50` | Agc | 48 | `0x9330e77`, `0x933b055`, `0x933b080`, `0x933b0a8`, `0x933bb6a` | substantial_function |
| 18 | `0x93690c0` | `0xa7eb618` | `0x80058c510` | Agc | 48 | `0x932ffef`, `0x93373e1`, `0x9337410`, `0x933743c`, `0x9337ef3` | substantial_function |
| 19 | `0x9368e50` | `0xa7eb4e0` | `0x8005948a0` | Agc | 43 | `0x41397f`, `0x413a07`, `0x413a8f`, `0x416a45`, `0x416ad1` | substantial_function |
| 20 | `0x9368fd0` | `0xa7eb5a0` | `0x800588890` | Agc | 43 | `0x653ba5`, `0x2c6f618`, `0x2c6fc75`, `0x2c703a7`, `0x2c705ec` | substantial_function |
| 21 | `0x9368fa0` | `0xa7eb588` | `0x8005881f0` | Agc | 42 | `0x653bc0`, `0x2c6f62f`, `0x2c6fc8c`, `0x2c703be`, `0x2c70603` | substantial_function |
| 22 | `0x93690e0` | `0xa7eb628` | `0x80058bd10` | Agc | 33 | `0x4284c2`, `0x428948`, `0x428984`, `0x428d55`, `0x428dc2` | substantial_function |
| 23 | `0x9368fc0` | `0xa7eb598` | `0x800588620` | Agc | 21 | `0xf734f1`, `0xf8023b`, `0x2c6f5aa`, `0x2c6f845`, `0x2c7015c` | substantial_function |
| 24 | `0x9369120` | `0xa7eb648` | `0x80058cc40` | Agc | 17 | `0x893886f`, `0x8939544`, `0x8939857`, `0x8939dab`, `0x893b8eb` | substantial_function |
| 25 | `0x9369150` | `0xa7eb660` | `0x80058cf60` | Agc | 17 | `0x411722`, `0x41478d`, `0x46b950`, `0x49d62d`, `0x4a75be` | substantial_function |
| 26 | `0x9368fb0` | `0xa7eb590` | `0x800588460` | Agc | 15 | `0x4a6fd7`, `0x4b3a14`, `0x4e74cf`, `0x6f90d5`, `0x7eddb4` | substantial_function |
| 27 | `0x93691c0` | `0xa7eb698` | `0x80058e5e0` | Agc | 14 | `0x41f57b`, `0x428214`, `0x428cff`, `0x42c362`, `0x42c3b0` | substantial_function |
| 28 | `0x9368dd0` | `0xa7eb4a0` | `0x800594500` | Agc | 13 | `0x42857f`, `0x428eb7`, `0x428f2a`, `0x428f5f`, `0x42b9ab` | invalid_packet_0x8a6c000c_family |
| 29 | `0x9368de0` | `0xa7eb4a8` | `0x800594570` | Agc | 13 | `0x4288a0`, `0x428a0e`, `0x428a5e`, `0x428aab`, `0x42bca2` | invalid_packet_0x8a6c000c_family |
| 30 | `0x9369000` | `0xa7eb5b8` | `0x800589070` | Agc | 13 | `0x665d2c`, `0x289a9c1`, `0x28a01ba`, `0x34f2aec`, `0x34f2bc3` | substantial_function |

The distribution is top-heavy: the top 5 stubs account for 922/2403
(38%) of sites, the top 11 for 1,548 (64%). The tail is long — 24
stubs have exactly one call site (mostly substantial initialisation-
style functions, called once); the Agc constant-return `GetSize`-like
stubs have at most one call site each (one has none), unlike the two
Driver constant stubs (63 and 2 sites).

## 4. SPRX-side pattern summary (all 84)

Patterns are byte-level classifications of the target function head in
the real guest SPRX (extent = distance to the next ≥6-byte `0xCC` run):

- `substantial_function` / `large_or_no_int3_run_in_2048B` — ordinary
  multi-instruction functions (the bulk; includes all heavy call-site
  leaders). No string references in the head that identify them.
- `invalid_packet_0x8a6c000c_family` (11 stubs, SPRX `0x8005943F0`–
  `0x800594CB0` region) — packet-descriptor processors: they test a
  byte at `[reg+1]`, default-return error `0x8A6C000C`
  (`AGC_ERROR_INVALID_PACKET` in the emulator's `src/libs/agc.cpp`),
  then patch fields. Family-level identification only.
- `patch_desc_magic_check_1234` (1 stub, rank 12, SPRX `0x8005967E0`) —
  validates a descriptor headed by the magic dword `"1234"` and a
  `0x18` size field; returns `0x8A6C0003/4/0x1F` on mismatch.
- `xor_eax_byte_write_ret` (1 stub, rank 7, SPRX `0x800594810`) —
  7-byte function: `xor eax,eax; mov byte [rdi+1],0x10; ret` — writes
  an opcode byte into a packet descriptor and returns 0/NULL-ish.
- `lea_ret_arg_times_4` (1 stub, rank 5, SPRX `0x800594E20`) —
  `lea eax,[rdi*4]; ret` shape: a size helper returning `4*arg`.
- `tail_jmp_wrapper` (1 stub, SPRX `0x800591A00`) — single `jmp rel32`
  into the SPRX (alias/thunk to another SPRX function).
- `const_ret` (13 stubs) — 6-byte `mov eax,imm32; ret`:
  - SPRX `0x80056B2D0`/`0x80056B2E0` (Driver, ×2): return `0x8A6C9018`.
    The emulator returns exactly `0x8A6C9018` from eight
    resource-registration Driver exports
    (`AgcDriverGetDefaultOwner`, `...RegisterOwner`, `...RegisterResource`,
    `...Unregister*`, `...InitResourceRegistration`,
    `...QueryResourceRegistrationUserMemoryRequirements`,
    `...GetResourceRegistrationMaxNameLength`,
    `...RegisterWorkloadStream`); the guest stubs returning it are
    almost certainly members of that family (confidence: **family
    medium, exact member low/not identifiable**). The `0x80056B2E0`
    one is nevertheless the #13 most-called AGC stub (63 sites).
  - `0x5951F0`-family / `0x594F10`-family (Agc): return `0x20` once
    (`0x800594E30`), `0x24`/`0x14`/`0x10` twice each (one in each of
    the two SPRX clusters — consistent with Dcb/Acb sibling pairs),
    and `0x8` four times (`0x800595280`, `0x8005950F0`,
    `0x800595160`, `0x8005952A0`). These are `*GetSize` packet-size
    constants.
    Emulator cross-reference (candidates, **not** identification):
    `0x20=32`: `AgcCbQueueEndOfPipeActionGetSize`,
    `AgcDcbAcquireMemGetSize`/`AgcAcbAcquireMemGetSize`;
    `0x24=36`: `AgcDcbAtomicMemGetSize`/`AgcAcbAtomicMemGetSize`;
    `0x14=20`: `AgcCbDispatchGetSize`, `AgcDcbCondExecGetSize`/
    `AgcAcbCondExecGetSize`, `AgcDcbDrawIndexOffsetGetSize`,
    `AgcDcbDrawIndirectGetSize`; `0x10=16`: `AgcDcbJumpGetSize`,
    `AgcAcbJumpGetSize`; `0x08=8`: `AgcDcbSetNumInstancesGetSize`,
    `AgcAcbEventWriteGetSize`, `AgcDcbStallCommandBufferParserGetSize`,
    `AgcDcbRewindGetSize`, …
    Confidence: **family (GetSize) high, exact name low** — constants
    are shared by several exports and this dump cannot disambiguate.

## 5. Naming attempts (negative results)

- Searched the executable and SPRX images for the emulator-export NID
  strings (e.g. `AgcCbNop`'s NID) as ASCII, and for the 8-byte
  base64-decoded / 4-byte forms of all 173 NIDs parsed from the
  emulator's AGC export list (`src/libs/libAgcDriver.cpp` in this
  checkout; the task's `core/libs/prx/libSceAgcDriver/Export.cpp`
  path does not exist here): **no hits** beyond chance level.
- No `sceAgc*` strings exist in the executable image; the SPRX images
  contain only diagnostic/assert strings (e.g. `[AgcDriver] Error …`),
  none adjacent to export entry points. No export pointer/name table
  pointing at the 84 targets was found inside the SPRX segments.

Conclusion: exact `sceAgc*` names for individual stub VAs are **not
recoverable from this dump alone**. Targets are therefore identified
by VA (stub/GOT/SPRX triple) plus the pattern family in §4. Unknown
targets keep VA ids, as instructed.

## 6. Caveats

- Raw `E8` byte scan, not control-flow-aware disassembly: a hit could
  in principle be an `0xE8` byte inside another instruction/immediate.
  The uniform-displacement false-positive expectation is ≈0.03 sites
  (§3), and sampled sites decode as aligned calls; residual risk is
  negligible but not formally zero.
- Only the RX text segment was call-scanned (data segments naturally
  contain spurious `0xE8` bytes); only the `p5` segment can contain
  executed guest code here.
- VAs are those of this loaded instance; rebasing/relocation in another
  capture would shift stub/GOT/SPRX addresses (relative structure —
  16-byte PLT stride, GOT adjacency, resolver — should persist).
- `libSceAgcDriver` results are reported separately from `libSceAgc`
  throughout; the task's "libSceAgc" scope is the 78-stub subset
  (2,332 sites), with the 6 Driver stubs (71 sites) included because
  they are interleaved in the same PLT/GOT block.

## 7. Reproduce

```
python3 tools/rage-native/scan_agc_callsites.py \
    --dump /mnt/hdd/ps5_dump_gta --top 30 \
    --json /tmp/agc_callsites.json
```

## Appendix: all 84 stubs in PLT order

| plt idx | stub VA | GOT VA | SPRX target | mod | push idx | E8 sites | E9 sites | pattern |
|---|---|---|---|---|---|---|---|---|
| 0 | `0x9368d50` | `0xa7eb460` | `0x8005915e0` | Agc | 646 | 1 | 0 | substantial_function |
| 1 | `0x9368d60` | `0xa7eb468` | `0x8005910a0` | Agc | 647 | 1 | 0 | substantial_function |
| 2 | `0x9368d70` | `0xa7eb470` | `0x8005917c0` | Agc | 648 | 1 | 0 | substantial_function |
| 3 | `0x9368d80` | `0xa7eb478` | `0x800591100` | Agc | 649 | 1 | 0 | substantial_function |
| 4 | `0x9368d90` | `0xa7eb480` | `0x800566970` | AgcDriver | 650 | 1 | 0 | substantial_function |
| 5 | `0x9368da0` | `0xa7eb488` | `0x8005669e0` | AgcDriver | 651 | 3 | 0 | substantial_function |
| 6 | `0x9368db0` | `0xa7eb490` | `0x800590000` | Agc | 652 | 1 | 0 | substantial_function |
| 7 | `0x9368dc0` | `0xa7eb498` | `0x8005943f0` | Agc | 653 | 130 | 0 | invalid_packet_0x8a6c000c_family |
| 8 | `0x9368dd0` | `0xa7eb4a0` | `0x800594500` | Agc | 654 | 13 | 0 | invalid_packet_0x8a6c000c_family |
| 9 | `0x9368de0` | `0xa7eb4a8` | `0x800594570` | Agc | 655 | 13 | 0 | invalid_packet_0x8a6c000c_family |
| 10 | `0x9368df0` | `0xa7eb4b0` | `0x8005945b0` | Agc | 656 | 10 | 0 | invalid_packet_0x8a6c000c_family |
| 11 | `0x9368e00` | `0xa7eb4b8` | `0x800594620` | Agc | 657 | 10 | 0 | invalid_packet_0x8a6c000c_family |
| 12 | `0x9368e10` | `0xa7eb4c0` | `0x800594660` | Agc | 658 | 106 | 0 | invalid_packet_0x8a6c000c_family |
| 13 | `0x9368e20` | `0xa7eb4c8` | `0x8005946e0` | Agc | 659 | 11 | 0 | invalid_packet_0x8a6c000c_family |
| 14 | `0x9368e30` | `0xa7eb4d0` | `0x800594760` | Agc | 660 | 1 | 0 | invalid_packet_0x8a6c000c_family |
| 15 | `0x9368e40` | `0xa7eb4d8` | `0x800594810` | Agc | 661 | 117 | 0 | xor_eax_byte_write_ret |
| 16 | `0x9368e50` | `0xa7eb4e0` | `0x8005948a0` | Agc | 662 | 43 | 0 | substantial_function |
| 17 | `0x9368e60` | `0xa7eb4e8` | `0x800594b70` | Agc | 663 | 4 | 0 | invalid_packet_0x8a6c000c_family |
| 18 | `0x9368e70` | `0xa7eb4f0` | `0x800594c50` | Agc | 664 | 4 | 0 | invalid_packet_0x8a6c000c_family |
| 19 | `0x9368e80` | `0xa7eb4f8` | `0x800594cb0` | Agc | 665 | 1 | 0 | invalid_packet_0x8a6c000c_family |
| 20 | `0x9368e90` | `0xa7eb500` | `0x80056b2d0` | AgcDriver | 666 | 2 | 0 | const_ret(0x8a6c9018) |
| 21 | `0x9368ea0` | `0xa7eb508` | `0x80056b2e0` | AgcDriver | 667 | 63 | 0 | const_ret(0x8a6c9018) |
| 22 | `0x9368eb0` | `0xa7eb510` | `0x80056b100` | AgcDriver | 668 | 1 | 0 | substantial_function |
| 23 | `0x9368ec0` | `0xa7eb518` | `0x80056b1c0` | AgcDriver | 669 | 1 | 0 | substantial_function |
| 24 | `0x9368ed0` | `0xa7eb520` | `0x800591a00` | Agc | 670 | 1 | 0 | tail_jmp_wrapper |
| 25 | `0x9368ee0` | `0xa7eb528` | `0x8005967e0` | Agc | 671 | 69 | 0 | patch_desc_magic_check_1234 |
| 26 | `0x9368ef0` | `0xa7eb530` | `0x800596fa0` | Agc | 672 | 2 | 0 | substantial_function |
| 27 | `0x9368f00` | `0xa7eb538` | `0x800597650` | Agc | 673 | 2 | 0 | large_or_no_int3_run_in_2048B |
| 28 | `0x9368f10` | `0xa7eb540` | `0x800598d80` | Agc | 674 | 5 | 0 | substantial_function |
| 29 | `0x9368f20` | `0xa7eb548` | `0x800599510` | Agc | 675 | 5 | 0 | substantial_function |
| 30 | `0x9368f30` | `0xa7eb550` | `0x80058a160` | Agc | 676 | 88 | 1 | substantial_function |
| 31 | `0x9368f40` | `0xa7eb558` | `0x80058a480` | Agc | 677 | 145 | 0 | substantial_function |
| 32 | `0x9368f50` | `0xa7eb560` | `0x80058a3e0` | Agc | 678 | 10 | 0 | substantial_function |
| 33 | `0x9368f60` | `0xa7eb568` | `0x80058a650` | Agc | 679 | 324 | 0 | substantial_function |
| 34 | `0x9368f70` | `0xa7eb570` | `0x80058a820` | Agc | 680 | 193 | 0 | large_or_no_int3_run_in_2048B |
| 35 | `0x9368f80` | `0xa7eb578` | `0x800594e20` | Agc | 681 | 130 | 0 | lea_ret_arg_times_4 |
| 36 | `0x9368f90` | `0xa7eb580` | `0x800594e30` | Agc | 682 | 2 | 0 | const_ret(0x20) |
| 37 | `0x9368fa0` | `0xa7eb588` | `0x8005881f0` | Agc | 683 | 42 | 1 | substantial_function |
| 38 | `0x9368fb0` | `0xa7eb590` | `0x800588460` | Agc | 684 | 15 | 0 | substantial_function |
| 39 | `0x9368fc0` | `0xa7eb598` | `0x800588620` | Agc | 685 | 21 | 0 | substantial_function |
| 40 | `0x9368fd0` | `0xa7eb5a0` | `0x800588890` | Agc | 686 | 43 | 0 | substantial_function |
| 41 | `0x9368fe0` | `0xa7eb5a8` | `0x800588d80` | Agc | 687 | 11 | 0 | substantial_function |
| 42 | `0x9368ff0` | `0xa7eb5b0` | `0x800588e50` | Agc | 688 | 48 | 0 | substantial_function |
| 43 | `0x9369000` | `0xa7eb5b8` | `0x800589070` | Agc | 689 | 13 | 0 | substantial_function |
| 44 | `0x9369010` | `0xa7eb5c0` | `0x8005951f0` | Agc | 690 | 1 | 0 | substantial_function |
| 45 | `0x9369020` | `0xa7eb5c8` | `0x800595220` | Agc | 691 | 1 | 0 | const_ret(0x24) |
| 46 | `0x9369030` | `0xa7eb5d0` | `0x800595230` | Agc | 692 | 1 | 0 | const_ret(0x14) |
| 47 | `0x9369040` | `0xa7eb5d8` | `0x800595240` | Agc | 693 | 1 | 0 | const_ret(0x10) |
| 48 | `0x9369050` | `0xa7eb5e0` | `0x800595280` | Agc | 694 | 1 | 0 | const_ret(0x8) |
| 49 | `0x9369060` | `0xa7eb5e8` | `0x8005952a0` | Agc | 695 | 0 | 1 | const_ret(0x8) |
| 50 | `0x9369070` | `0xa7eb5f0` | `0x80058b490` | Agc | 696 | 49 | 0 | substantial_function |
| 51 | `0x9369080` | `0xa7eb5f8` | `0x80058b960` | Agc | 697 | 8 | 0 | substantial_function |
| 52 | `0x9369090` | `0xa7eb600` | `0x80058c080` | Agc | 698 | 114 | 0 | substantial_function |
| 53 | `0x93690a0` | `0xa7eb608` | `0x80058c130` | Agc | 699 | 120 | 0 | substantial_function |
| 54 | `0x93690b0` | `0xa7eb610` | `0x80058c340` | Agc | 700 | 5 | 0 | substantial_function |
| 55 | `0x93690c0` | `0xa7eb618` | `0x80058c510` | Agc | 701 | 48 | 0 | substantial_function |
| 56 | `0x93690d0` | `0xa7eb620` | `0x80058c7a0` | Agc | 702 | 81 | 0 | substantial_function |
| 57 | `0x93690e0` | `0xa7eb628` | `0x80058bd10` | Agc | 703 | 33 | 0 | substantial_function |
| 58 | `0x93690f0` | `0xa7eb630` | `0x80058c860` | Agc | 704 | 11 | 0 | substantial_function |
| 59 | `0x9369100` | `0xa7eb638` | `0x80058c940` | Agc | 705 | 9 | 0 | substantial_function |
| 60 | `0x9369110` | `0xa7eb640` | `0x80058b350` | Agc | 706 | 9 | 0 | substantial_function |
| 61 | `0x9369120` | `0xa7eb648` | `0x80058cc40` | Agc | 707 | 17 | 2 | substantial_function |
| 62 | `0x9369130` | `0xa7eb650` | `0x80058ccf0` | Agc | 708 | 7 | 0 | substantial_function |
| 63 | `0x9369140` | `0xa7eb658` | `0x80058cdb0` | Agc | 709 | 4 | 1 | substantial_function |
| 64 | `0x9369150` | `0xa7eb660` | `0x80058cf60` | Agc | 710 | 17 | 0 | substantial_function |
| 65 | `0x9369160` | `0xa7eb668` | `0x80058d470` | Agc | 711 | 2 | 0 | substantial_function |
| 66 | `0x9369170` | `0xa7eb670` | `0x80058d730` | Agc | 712 | 58 | 1 | large_or_no_int3_run_in_2048B |
| 67 | `0x9369180` | `0xa7eb678` | `0x80058e290` | Agc | 713 | 53 | 0 | substantial_function |
| 68 | `0x9369190` | `0xa7eb680` | `0x80058e3f0` | Agc | 714 | 1 | 0 | substantial_function |
| 69 | `0x93691a0` | `0xa7eb688` | `0x80058e4b0` | Agc | 715 | 2 | 0 | substantial_function |
| 70 | `0x93691b0` | `0xa7eb690` | `0x80058e550` | Agc | 716 | 2 | 0 | substantial_function |
| 71 | `0x93691c0` | `0xa7eb698` | `0x80058e5e0` | Agc | 717 | 14 | 0 | substantial_function |
| 72 | `0x93691d0` | `0xa7eb6a0` | `0x80058e670` | Agc | 718 | 2 | 0 | substantial_function |
| 73 | `0x93691e0` | `0xa7eb6a8` | `0x80058e700` | Agc | 719 | 4 | 0 | substantial_function |
| 74 | `0x93691f0` | `0xa7eb6b0` | `0x80058ea00` | Agc | 720 | 8 | 0 | substantial_function |
| 75 | `0x9369200` | `0xa7eb6b8` | `0x80058f440` | Agc | 721 | 1 | 0 | substantial_function |
| 76 | `0x9369210` | `0xa7eb6c0` | `0x80058f390` | Agc | 722 | 2 | 0 | substantial_function |
| 77 | `0x9369220` | `0xa7eb6c8` | `0x800594ee0` | Agc | 723 | 1 | 0 | substantial_function |
| 78 | `0x9369230` | `0xa7eb6d0` | `0x800594f10` | Agc | 724 | 1 | 0 | const_ret(0x24) |
| 79 | `0x9369240` | `0xa7eb6d8` | `0x800594f20` | Agc | 725 | 1 | 0 | const_ret(0x14) |
| 80 | `0x9369250` | `0xa7eb6e0` | `0x800594f50` | Agc | 726 | 1 | 0 | const_ret(0x10) |
| 81 | `0x9369260` | `0xa7eb6e8` | `0x800595060` | Agc | 727 | 3 | 0 | substantial_function |
| 82 | `0x9369270` | `0xa7eb6f0` | `0x8005950f0` | Agc | 728 | 1 | 0 | const_ret(0x8) |
| 83 | `0x9369280` | `0xa7eb6f8` | `0x800595160` | Agc | 729 | 1 | 0 | const_ret(0x8) |
