# hle-gap-finder — static missing-HLE report for PS5 titles on KytyPS5

Parses a title's ELF (or SELF wrapper) **without booting it**: program headers,
dynamic section, import-lib/module tables, JMPREL imports (the PS5 layout), then
joins every NID against:

1. the **PS5 13.60 firmware NID inventory** ([xdCloudy/PS5-13.60-Function-Stub-Library](
   https://github.com/xdCloudy/PS5-13.60-Function-Stub-Library) JSONLs, fetched on
   demand into `inventory/`) — gives the firmware symbol name for each NID;
2. Kyty's own **registered-NID list** (`--kyty-nids`, generated from the source:
   `grep -rhoE 'LIB_(FUNC|OBJECT)\("[A-Za-z0-9_+-]+"' src/libs src/kernel | grep -oE '"[^"]+"' | tr -d '"' | sort -u`)
   — marks what the emulator already covers.

Outputs (prefix-configurable):
- **`.md`** — the per-library report: every import with its firmware name and
  covered/missing status, plus a summary (total imports, Kyty coverage %, the gaps);
- **`.json`** — the structured gaps (machine-usable);
- **`-stubs.cpp`** — a Kyty-shaped C++ stub skeleton for the missing NIDs:
  `LIB_NAME` + `LIB_FUNC` per missing import, grouped by library, firmware-named
  where known. It is a scaffold: check the library/module names and includes
  against your tree before adding it to the build.

## Usage

```bash
# generate the kyty NID list from your kyty checkout
grep -rhoE 'LIB_(FUNC|OBJECT)\("[A-Za-z0-9_+-]+"' src/libs src/kernel \
  | grep -oE '"[A-Za-z0-9_+-]+"' | tr -d '"' | sort -u > kyty-nids.txt

# run it (downloads only the firmware inventories it needs, cached in inventory/)
python3 hle_gap_finder.py /path/to/eboot.bin \
  --kyty-nids kyty-nids.txt \
  --title-name "Your Title" --title-id PPSA12345 \
  --out-prefix report
```

## Validated on

- A retail PS5 title (content 01.002.001): 730 imports across 54 libraries and 65%
  Kyty coverage. The two imports unresolved at that point (`8ntsRd07EQA` =
  sceTextToSpeech2Speak, `pA8xxaySl7A` = sceVideoOutSetGlobalBlendSpace) were
  reported with their firmware names.
- SELF layout: an uncompressed 12-segment SELF wrapper (chunk-mapped reads, the
  same model Kyty's loader uses). Encrypted SELF files are out of scope.

No game files or firmware inventories are included here; the inventory is fetched at
runtime or supplied through `--inventory`.

## Notes

- The PS5 JMPREL entry layout is NOT standard Elf64_Rela: 24 bytes as
  `{u32 got_va, u32 reserved, u32 type, u32 symbol index, u64 zeros}`.
- The dynamic table holds several null-terminated sub-tables; walk past DT_NULLs.
- Modern titles anonymize library/module ids in symbol names (`NID#A#B`); the real
  names live in the import-lib/module tables (`DT_OS_IMPORT_LIB_1`/`DT_OS_NEEDED_MODULE_1`,
  each entry packing `{id u16, version u16, strtab-offset u32}`).
- Symtab/strtab pointers are VM addresses (translate via memsz coverage — some
  titles' tables live past their phdr's filesz).
