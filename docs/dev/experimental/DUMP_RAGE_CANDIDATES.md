# K2 — RAGE / engine candidates from the PS5 dump (main executable segments)

Derived facts only (names, VAs, counts). No dump bytes are reproduced in this repo.
Source dump (private, read-only, not copied): `/mnt/hdd/ps5_dump_gta/`,
files `0000..0006` (`*_p*_executable.bin`), VA `0x400000–0xEBC8000`, 243,040,256 B total.

## 0. Provenance / blockers

- `docs/dev/experimental/INTERCEPTION_MAP.md`, `DUMP_CAPTURE_PLAN.md`, and branch
  `experimental/rage-native-backend` were **not found in any reachable checkout**
  (checked `KytyPS5` @ `ps5-pkg-streaming` c847250e, `KytyPS5-chenxiao07`, `sharpemu`;
  no such branch, no file matching those names). §4 therefore maps candidates onto a
  provisional promotion ladder inferred from the task wording, **not** onto literal
  C1–C11 definitions. The parent session must re-map §4 onto the real C1–C11 once
  `INTERCEPTION_MAP.md` is available.
- Scans were bounded: one segment at a time via `mmap`, ASCII strings `len >= 6`
  (plus targeted raw-substring checks for rare terms), intermediates kept in
  `/tmp/opencode/k2/` only. Nothing committed/pushed by this workstream.

Segment inventory (prot suffix as in filename; `p5/p1/p3` read as r-x/r--/rw-*, unconfirmed):

| seg | VA range | size | strings ≥6 | character |
|---|---|---|---|---|
| 0000 | 0x400000–0x936C000 | 150,388,736 | 216,928 | code; almost all "strings" are accidental code bytes |
| 0001 | 0x936C000–0xA2CC000 | 16,121,856 | 13,415 | main string pool (pool proper ≈0xA04xxxx–0xA06xxxx) + binary blobs |
| 0002 | 0xA2CC000–0xA7F0000 | 5,390,336 | 2 | pointer-dense .data.rel.ro-like region (see §3) |
| 0003 | 0xA7F0000–0xA81C000 | 180,224 | 0 | writable, binary |
| 0004 | 0xA81C000–0xA990000 | 1,523,712 | 1,280 | read-only binary, few strings |
| 0005 | 0xA990000–0xAFE0000 | 6,619,136 | 4,539 | writable data |
| 0006 | 0xAFE0000–0xEBC8000 | 62,816,256 | 8,633 | writable data, large tables |

Total printable strings ≥6: **244,797** (of which 216,928 are in the code segment and
are overwhelmingly accidental — treat seg 0000 "strings" as noise unless noted).

## 1. Filtered string candidates (Task 1)

Smart (word/CamelCase-aware) regexes, so e.g. `coverage`, `password`, `withdraw`
do not count as `rage`/`Pass`/`Draw`. Raw case-insensitive substring counts were
run separately to verify the rare terms (see §1.9). Group counts (a string may be
in two groups): Shader 120, Pass 36, Render 19, Pixel 17, Rockstar 16, Material 10,
gfx 9, UI_nav 6, Vertex 6, Draw 5. grc / CommandList / SwapChain / RAGE(smart) /
Tempest: **0** (see §1.9 for the two genuine `Rage`/`RAGE` tokens the smart regex missed).

Almost everything genuine lives in seg 0001. The vocabulary is dominated by
Scaleform (`scaleform.gfx.*`, `scaleform_shaders_*`, AS3 binding names) and PSR
shader-pool names (`psr_*`), plus Sony `Agc::Toolkit::*` names — **not** by
plain `grc*` engine class names.

### 1.1 Shader (n=120; seg0001 118, seg0006 2) — by prefix

- `psr_*…shader_mesh_*` (n=96): ray/geometry-builder shader names. Representative
  subfamilies (1 ex. each): `psr_morton_build_qbvh_tri_node_shader_mesh_1`
  @0xa05378d; `psr_morton_compute_bounding_box_for_triangles_shader_mesh_0`
  @0xa0570c3; `psr_qbvh_fan_refit_async_shader_mesh_1` @0xa057323;
  `psr_decompress_compute_fan_node_shader_mesh_0` @0xa05bddd;
  `psr_splitting_compute_split_priority_for_triangle_no_splitting_shader_mesh_0`
  @0xa05cbdf. (Broader `psr_*` token family in seg 0001: 515 names incl.
  `…_uint16x3`/`…_refittable` variants — count only.)
- `scaleform_shaders_*` (n=17): cmatrix @0xa0512ad, base_text @0xa053f9f,
  liverenderer @0xa057ab4, cb_%08X @0xa05a75a, base1 @0xa05b5d8,
  depth_based @0xa05b5f0, Blip @0xa05b60e, base4/base5 @0xa05c568/0xa05c580,
  mask_clear @0xa05c598, DisplacementMap @0xa063aee, blurs @0xa064988,
  shadows @0xa06566d, swatch @0xa0664c4, base @0xa05e4ab, base2 @0xa0672fb,
  base3 @0xa068105.
- other (n=7): `.shader_text` @0xa054d40, `.shader_header` @0xa06bc3d,
  `shader` @0xa055f1f, `shader_binning_utils` @0xa06c650,
  `platform:/shaders/v2` @0xe783d40 and @0xe7f1f80 (seg0006, duplicate entries).

Supplementary: `Agc::Toolkit::*` compute/pixel shader intrinsic names n=62, all
seg0001 (e.g. `Agc::Toolkit::cs_copytexture2d_f2s_c`, `…pix_clear_32_abgr_p`);
plus lone `sce::Psr` (token in seg0001 pool).

### 1.2 Pass (n=36, minus false positives below)

- `psr_*pass*` (n=21): e.g. `psr_single_pass_scan_uint32` @0xa050a69,
  `psr_reduce_pass_float_indirect` @0xa05949f,
  `psr_bitonic_sort_pass_key_value_indirect` @0xa06c301.
- `alphaPrepass*` / gbuffer pass names (n≈12): `alphaPrepassSpatterfire_draw`
  @0xa050efe, `alphaPrepassfire_vehicleglass_backface_draw` @0xa051ef9,
  `deferred2gbuff2pass_draw` @0xa06ac4d, `deferred2gbufffire2pass_draw` @0xa060cd9.
  Several early hits @0x9eaea3e–0x9ec03ff are fragments inside a packed binary
  blob in seg0001 (low confidence, excluded from the representative list).
- False positives excluded: `derpass` @0x690d18f (code bytes), `OverpassMedium`
  @0xa05d2c4, `Filtered Bandpass` @0xa054be2 (audio).

### 1.3 Render (n=19) — all

seg0001: `trailmaprender` @0xa053b92, `setRendererString` @0xa0541d0,
`getRendererString` @0xa058d1d, `getRendererFloat` @0xa05c881,
`setRendererFloat` @0xa05e6d3, `render` @0xa05a971,
`cascadeshadows_rendering` @0xa05c132, `water_micro_geom_renderer` @0xa062860,
`ptx_prerender` @0xa06613b, `Subrender:%02u` @0xa066450,
`renderconfigs` @0xa066cb8, `water_compressed_simulation_rendertarget` @0xa068ced,
`htmlRender` @0xa06b0cd, `LiveRenderer` @0xa2aafb5;
seg0006: `Subrender:00..03` @0xeab6548–0xeab6608 (4 entries, stride 0x40 —
runtime instances of the seg0001 format string, not new names).

### 1.4 Pixel (n=17), Material (n=10), Vertex (n=6), Draw (n=5)

Pixel (seg0001): `pixelSnapping/PixelSnapping` @0xa0531a6/0xa054fca,
`setPixel32` @0xa057b52, `getPixel32` @0xa0665bf, `setPixel/setPixels/getPixels/getPixel`
@0xa05d62f/0xa05d638/0xa061e52/0xa069249, `pixelAspectRatio` @0xa057e53,
`pixelDissolve` @0xa05b68a, `pixelBounds` @0xa05d814, `subpixel` @0xa063d63,
`pixelHinting` @0xa064a4d, `copyPixels` @0xa051394, plus 2 `Agc::Toolkit::…cleartopixel…`
@0xa05cbbb/0xa06c109. Most are Scaleform/AS3 API names, not engine rasterizer names.
Material (seg0001): `common:/data/materials` @0xa0511ff, `Material Preset %d`
@0xa051dfb, `materials:` @0xa05c49f, `mbs_material_database` @0xa062c56,
`materialContribution` @0xa063671, `PropMaterial` @0xa065ea9,
`materialcolors:` @0xa066408, `vertexmaterial:` @0xa06721a, `materialcolor`
@0xa06804e, `vertedgematerial:` @0xa06c965.
Vertex (seg0001+0006): `StreamVertex` @0xa054e74 and @0xeac4f38,
`StartVertexLocation` @0xa0662f0, `BaseVertexLocation` @0xa068f33,
`VertexCountPerInstance` @0xa069dbd, `vertexmaterial:` (above).
Draw: `DrawIndexedIndirectArgs` @0xa057985, `DrawIndirectArgs` @0xa06c8b3,
`DrawableStore` @0xa05f338 and @0xeb925b0 (seg0006), `DrawText Manager` @0xa053fda.
The two `*IndirectArgs` names are the closest plain-text draw-call vocabulary found.

### 1.5 gfx (n=9) — Scaleform, not engine gfx

`scaleform.gfx` @0xa0505dd, `scaleform.gfx.Extensions.enabled` @0xa05e474,
`scaleform.gfx.MouseCursorEvent` @0xa06834a,
`scaleform.gfx.Extensions.noInvisibleAdvance` @0xa0690f2, `gfxfontlib_%s%s`
@0xa05b152, `gfxfontlib.swf` @0xa2c0274, `gamepad_icons.gfx` @0xa06aa5b,
`gamepad_icons%s.gfx` @0xa06aa6d; `gfxfontl` @0x918c6e7 is a code-segment fragment.

### 1.6 Rockstar (n=16, seg0001)

Dotted namespaces (n=5): `rockstar.fwui.display.TiledImage` @0xa056685,
`rockstar.input_icons.InputIconTarget/InputIconV2/InputIconHint`
@0xa05999c/0xa05c53a/0xa06006d, `rockstar.display.StealthRings` @0xa05d1ae.
Domains (n=8): `*.rockstargames.com` forms @0xa054dec–0xa06c918.
Other: `RockstarAccount` @0xa053038, `RockstarId` @0xa053ea9,
`rockstar_message` @0xa06bacf.

### 1.7 UI / navigational (supplementary loose pass, data segs)

- `hud`: 6 genuine of 8 raw hits — `general.hud.ThreatRing` @0xa050c6e,
  `general.hud.Compass` @0xa05486a, `general.hud.Altimeter` @0xa060a18,
  `hud_textures` @0xa0584cb, `HUD_Map_Expand_Reveal_Sounds` @0xa06276f,
  `HUD_Toast_Soundset` @0xa068bcb (2 hits are base64/packed-data fragments).
- `menu`: `showDefaultContextMenu` @0xa05050f, `contextMenu` @0xa05d65a,
  `trackAsMenu` @0xa067454, `STRING_MENU` @0xa0516a5, `CONTEXT_MENU` @0xa056df3,
  `KEYNAME_MENU` @0xa06072a, `Menu` @0xa063dd7 (+2 AS3 "not implemented" strings).
  `frameNum` @0xa05f3cd is a substring false positive (`meNu`), excluded.
- `navigat`: 1 — `navigateToURL` @0xa05317d (Scaleform/AS3).
- `frontend`: 1 — `FRONTEND` @0xa06185d.
- `scaleform` (any): 25 hits, all seg0001 (see §1.1/§1.5 + `ScaleformStore` @0xa056be8).
- `fwui`/dotted UI: `rockstar.fwui.display.TiledImage` (above),
  `fwuiMapInstanceTXD_%s` @0xa064964, `fwuiObjectBase%p` @0xa0680f4,
  `platform:/data/ui/loose/…` paths (path-prefix family `common:/|platform:/data/…`
  n=210 in seg0001 — count only, not listed).
- `.swf/.gfx` files: `font_lib_efigs.swf` @0xa05a222, `gfxfontlib.swf`? (§1.5),
  `gamepad_icons*.gfx` (§1.5). `present/flip`: only `GPU Flip Event` @0xa05ff17
  (plus `…alpha_flipbook` shader fragment). No `drawlist/renderlist/commandbuffer`
  vocabulary at all (n=0).

### 1.8 The two genuine RAGE tokens (missed by the ≥6 smart pass)

- `Rage.fwLocalisedStringScript` @**0xa055a15** (seg0001, exact string start).
  Dotted-namespace form, consistent with a script/UI binding name — not by itself
  evidence of an engine class.
- `RAGE` (bare, 4 chars — below the ≥6 threshold) @**0xa056c05** (seg0001).

### 1.9 Negative results (verified by raw substring counts over all 7 segments)

| term | raw hits (case-insens.) | verdict |
|---|---|---|
| `grc` | 2 (seg0000 @0x6cea6e5, seg0001 @0x9fc6f90) | both inside binary garbage (`GrC…`, `Wgrc{`); **no engine `grc*` names** |
| `rage` | 11 | 2 genuine (§1.8); rest `Mirage`, `storage`, `coverage`, `userAgent`, packed data |
| `tempest` | 0 | absent |
| `swapchain` | 0 | absent |
| `commandlist` / `commandqueue` | 0 | absent (also `drawlist/renderlist/commandbuffer` = 0) |

Conclusion of Task 1: plain-text engine vocabulary is essentially absent from the
executable segments; what survives is (a) PSR shader-pool names, (b) Scaleform/AS3
binding + shader names, (c) Sony `Agc::Toolkit::*` names, (d) a handful of generic
words (`DrawIndexedIndirectArgs`, `StreamVertex`, material paths). Engine class
names, if present at all, are hashed/encoded or live outside these segments.

## 2. RTTI / vtable hunt (Task 2)

Criteria: Itanium-style typeinfo `[vptr, name_ptr]` with a *repeated* cxxabi vptr
and `_ZTS…`-style names; vtables `[offset-to-top, rtti_ptr, fn…]` with sane header
and 16-byte-aligned function pointers; cross-link vtable→typeinfo.

Findings — **negative for standard RTTI**:

- Mangled names: 0 genuine `_ZTS…`/`_Z…` class names in data segments
  (only `_ZQTToo` in seg0005, a packed-data fragment). `::` names found are
  `Agc::Toolkit::*` (62) and `sce::Psr` — Sony toolkit names, not game classes.
- Loose `[text-ptr, name-ptr]` pairs: 387, but with **279 distinct** "vptrs"
  (top value only 20×) — coincidences inside seg0002's dense pointer region,
  not `__class_type_info` records. No dominant/repeated cxxabi vptr exists.
- Vtable-shaped runs in writable/ro segs 0001/0004/0005/0006: 189 runs ≥4
  qwords pointing into the text segment; only 2 pass even a loose header test
  (`|offset-to-top| ≤ 0x2000`, rtti-ptr in exe range), and both are false
  positives in packed byte data — e.g. @0xc567858 preceded by `[0x12c, self-ptr]`
  followed by unaligned sequential bytes `0x48008e, 0x480095, …`; likewise
  @0xad5bd50. Longest seg0006 run (413 @0xb9c7288) is packed small-int data
  (`0x840140, 0xc4014d, …`), header garbage. **No credible C++ vtable header
  linking a name anywhere in the writable segments.**
- Cross-links vtable-header → typeinfo candidate: **0**.

Positive but low-confidence custom structures (seg0002, 0xA2CC000–0xA7F0000):

- **Descriptor triples** `[tag, name_ptr → seg0001 pool, 0]`, stride 24:
  **1,630** instances concentrated at VA ≈0xa2f0000–0xa311288 (top 64 KiB pages:
  offset 3 and 4). Names are member/property-style (`matrix`, `toString`,
  `loadBytes`, `SKEL_PELVIS`, `vfuniforms`, `scaleform_shaders_liverenderer`, …),
  tags are small structured ints (top tags 0x2A00050 ×19, 0xEBBC…-range ×17).
  This is a custom reflection/descriptor serialization (looks Scaleform-flavoured),
  **not** std RTTI: it names members, and no class identity can be read off it
  from the dump alone.
- **Aligned function-pointer arrays**: 553,261 qwords in seg0002 point into the
  text segment (99.8% sampled are 16-byte aligned); 22,040 runs ≥4, many in a
  repeating ~196-entry table at stride ≈0x660 (e.g. runs @0xa6167b8+,
  len 196–202, headers `[ptr, 0xA00000000000000, 0, 0]` — *not* an
  offset-to-top/rtti pair). Dispatch tables of some kind; purpose unproven.
- **RW references into seg0002**: seg0006 contains 4,307 qwords exactly equal to
  seg0002 run-start VAs, seg0005 contains 58. These prove seg0002 tables are
  referenced from writable data, but carry no class-name information.

Honest confidence: *high* that std Itanium RTTI is absent/stripped in these
segments; *medium* that seg0002 holds custom name-descriptor + dispatch tables;
*low* for any specific class identification from §2 evidence.

## 3. Top candidates (for follow-up, not promotions)

1. `Rage.fwLocalisedStringScript` @0xa055a15 — only dotted `Rage.*` name found.
2. seg0002 descriptor triples @≈0xa2f0000–0xa311288 (1,630) — only name↔structure
   linkage in the dump; resolve tag semantics before treating any entry as a class.
3. `DrawIndexedIndirectArgs` @0xa057985 / `DrawIndirectArgs` @0xa06c8b3 — only
   draw-call-adjacent plain names.
4. PSR shader family (`psr_*`, 515 tokens; 96 `…shader_mesh_*`) — names a shader
   pool, gives no class/function identity.
5. seg0002 ~196-entry dispatch tables (e.g. @0xa6167b8) — structural only.

## 4. Cross-reference vs INTERCEPTION_MAP C1–C11 (Task 3) — PROVISIONAL

`INTERCEPTION_MAP.md` was not reachable (§0), so literal C1–C11 mapping is
impossible here. Provisional promotion ladder inferred from the task text:
**S1** name/string evidence → **S2** VA/structure linkage in dump → **S3**
runtime xref / behavioural verification → **S4** proven/promoted.
**Per the promotion rule as stated in the task, nothing below can exceed S2
from dump evidence alone, and none is 'proven'.**

| candidate | S1 name | S2 linkage | S3 runtime | S4 proven | note |
|---|---|---|---|---|---|
| `Rage.fwLocalisedStringScript` @0xa055a15 | ✔ | ✘ | ✘ | ✘ | dotted script-binding-style name only |
| `RAGE` @0xa056c05 | ✔ (bare token) | ✘ | ✘ | ✘ | 4-char token, context unknown |
| seg0002 descriptor triples (1,630) | ✔ (member names) | ✔ weak (name_ptr linkage) | ✘ | ✘ | custom descriptors, not RTTI; class identity unreadable |
| seg0002 dispatch tables (~196-entry) | ✘ | ✔ weak (structure + RW refs) | ✘ | ✘ | no names, no vtable header |
| `DrawIndexedIndirectArgs` / `DrawIndirectArgs` | ✔ | ✘ | ✘ | ✘ | generic vocabulary only |
| PSR / Scaleform shader names (96+17) | ✔ | ✘ | ✘ | ✘ | shader-pool names, already known families |
| `grc*`, `Tempest`, `SwapChain`, `CommandList` hooks | ✘ absent | ✘ | ✘ | ✘ | zero genuine hits — any C-item premised on these strings needs another evidence source |
| std RTTI / vtable class identification | ✘ absent | ✘ | ✘ | ✘ | §2 negative result |

Action for parent: re-map the rows above onto the real C1–C11 definitions
(match by the S1/S2 columns), and treat every row as **candidate only** until
runtime xref evidence (S3) exists. Rows premised on `grc*`/`Tempest`/
`SwapChain`/`CommandList` plain strings should be marked *unsupported by dump*.

## 5. Method / reproducibility

- Strings: per-segment `mmap` + regex `[\x20-\x7e]{6,}`, smart per-group regexes
  (§1), then raw case-insensitive substring verification for rare terms (§1.9)
  and exact NUL-delimited recovery for the §1.8 tokens.
- RTTI: aligned-qword scan of segs 0001–0006 (one at a time): name-ptr targets
  (20,533 token strings), `[vptr,name_ptr]` pairs, ≥4-length text-pointer runs,
  header sanity (`offset-to-top`, rtti-ptr range, 16 B alignment), seg0002
  triple pattern `[tag∈(0,0x10000000), name_ptr→seg0001, 0]`, and RW→seg0002
  run-start reference counts.
- Scanner scripts and full TSV/JSON intermediates were kept under
  `/tmp/opencode/k2/` (not in repo); this file contains only derived facts
  (names, VAs, counts, ranges) extracted from them.
