#!/usr/bin/env python3
"""hle_gap_finder.py — static missing-HLE report for PS5 titles on KytyPS5.

Parses a title's ELF (or the SELF wrapper around it) WITHOUT running anything:
walks program headers + the dynamic section, collects every imported symbol
(NID#Library#Module), groups by library/module, and joins each NID against:
  1. the PS5 13.60 firmware NID inventory (xdCloudy/PS5-13.60-Function-Stub-Library
     JSONL files, cached in inventory/, fetched on demand) — gives the firmware
     symbol name;
  2. optionally, Kyty's own registered-NID list (--kyty-nids FILE, one NID per line —
     generated from the kyty source: grep the LIB_FUNC/LIB_OBJECT NIDs) — marks what
     Kyty already covers.

Outputs:
  * <prefix>.md    — the markdown report (per-library tables, coverage, the gaps);
  * <prefix>.json  — the structured gaps (machine-usable);
  * <prefix>-stubs.cpp — the Kyty-shaped C++ HLE stub skeleton for the missing NIDs
    (paste into src/libs/, fill the bodies, add to the build — the scaffold step).

SELF files: PS5 SELF wrappers whose segments are uncompressed (fake SELF / plain
dump SELF) are parsed through the segment table exactly as kyty's loader does.
Encrypted SELF files are out of scope: provide the decrypted ELF.

Usage:
  hle_gap_finder.py <title.elf|title.self> [--kyty-nids FILE] [--inventory DIR]
                    [--title-name NAME] [--title-id ID] [--out-prefix PREFIX]
"""
import argparse, glob, json, os, re, struct, sys, urllib.request
from collections import defaultdict

ELF_MAGIC = b"\x7fELF"
SELF_MAGIC = b"\x54\x14\xf5\xee"
PT_LOAD, PT_DYNAMIC = 1, 2
DT_OS_SYMTAB, DT_OS_STRTAB, DT_OS_SYMTABSZ = 0x61000039, 0x61000035, 0x6100003f
DT_OS_JMPREL, DT_OS_PLTRELSZ = 0x61000029, 0x6100002d
DT_OS_IMPORT_LIB, DT_OS_NEEDED_MODULE = 0x61000015, 0x6100000f

INV_BASE = "https://raw.githubusercontent.com/xdCloudy/PS5-13.60-Function-Stub-Library/main/"

def parse_title(path, max_read):
    """Return (imports, map_info). Reads the container, applies the SELF chunk map if present."""
    data = open(path, "rb").read(max_read)
    if data[:4] == ELF_MAGIC:
        segs, elf_base = [], 0
    elif data[:4] == SELF_MAGIC:
        num = struct.unpack_from("<H", data, 0x18)[0]
        segs = []
        for i in range(num):
            typ, soff, csize, dsize = struct.unpack_from("<QQQQ", data, 0x20 + i * 32)
            segs.append((typ, soff, csize, dsize))
        elf_base = 0x20 + num * 32
    else:
        raise ValueError(f"{path}: not an ELF or SELF (magic {data[:4].hex()})")
    inner = data[elf_base:]
    e_phoff = struct.unpack_from("<Q", inner, 0x20)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", inner, 0x36)
    phdr_start, phdr_size, loads, dyn = {}, {}, [], None
    for i in range(e_phnum):
        o = e_phoff + i * e_phentsize
        p_type, p_flags = struct.unpack_from("<II", inner, o)
        p_offset, p_vaddr, _, p_filesz, p_memsz = struct.unpack_from("<QQQQQ", inner, o + 8)
        phdr_start[i], phdr_size[i] = p_offset, p_filesz
        if p_type == PT_LOAD:
            loads.append((p_vaddr, p_filesz, p_offset, p_filesz))
        elif p_type == PT_DYNAMIC:
            dyn = (p_offset, p_filesz)
    if dyn is None:
        raise ValueError("no PT_DYNAMIC segment")
    # The SELF chunk map: each segment with the 0x800 bit stores the ELF file range
    # [phdr.p_offset, +p_filesz] at its own container offset (uncompressed chunks only;
    # kyty's loader has the same constraint). ELF file offsets read through the map.
    map_segs = []
    for (typ, soff, csize, dsize) in segs:
        if (typ & 0x800) and dsize == csize:
            pid = (typ >> 20) & 0xFFF
            if pid in phdr_start:
                map_segs.append((phdr_start[pid], phdr_size[pid], soff))
    def eread(foff, n):
        if not map_segs:
            return data[foff:foff + n]
        for pstart, psz, soff in map_segs:
            if pstart <= foff < pstart + psz:
                return data[soff + (foff - pstart): soff + (foff - pstart) + n]
        raise ValueError(f"ELF offset 0x{foff:x} outside every SELF segment")
    # The dynamic-table pointers (symtab/strtab) are VM addresses in the memsz space —
    # some titles' tables live past their phdr's filesz in the memsz-only
    # tail. Translate VA -> container offset through the phdr with memsz coverage, then
    # through the SELF chunk map.
    phdr_vaddr = {}
    for i in range(e_phnum):
        phdr_vaddr[i] = struct.unpack_from("<Q", inner, e_phoff + i * e_phentsize + 16)[0]
    def va2off(va, use_filesz=False):
        # symtab/strtab pointers are VM addresses (memsz space); the import-lib/module
        # name VAs are strtab-relative FILE offsets (the table stores name VA low 32 bits
        # as an offset INTO strtab, per kyty's names + (need & 0xffffffff)).
        limit = "filesz" if use_filesz else "memsz"
        for i in range(e_phnum):
            if phdr_size[i] and phdr_vaddr[i] <= va < phdr_vaddr[i] + phdr_size[i]:
                return phdr_start[i] + (va - phdr_vaddr[i])
        raise ValueError(f"VA 0x{va:x} not in any PT_LOAD ({limit})")
    def cstr(va, cap=4096):
        return eread(va2off(va), cap).split(b"\0")[0].decode("utf-8", "replace")
    dyn_entries, i, nulls = {}, 0, 0
    d_off, d_size = dyn
    # PS5 dynamic tables contain several null-terminated sub-tables (the loader walks
    # past the nulls): do not stop at the first DT_NULL.
    while i + 16 <= d_size:
        chunk = eread(d_off + i, 16)
        if len(chunk) < 16:
            break
        tag, val = struct.unpack("<Qq", chunk)
        if tag == 0:
            nulls += 1
        else:
            dyn_entries.setdefault(tag, []).append(val)
        i += 16
    def pick(std_tag, os_tag):
        v = dyn_entries.get(std_tag) or dyn_entries.get(os_tag)
        if v is None:
            raise KeyError(f"neither standard tag 0x{std_tag:x} nor OS tag 0x{os_tag:x} present")
        return v[0] if isinstance(v, list) else v
    symtab = va2off(pick(6, DT_OS_SYMTAB))
    strtab = va2off(pick(5, DT_OS_STRTAB))
    jmprel = va2off(pick(23, DT_OS_JMPREL))
    jmprelsz = pick(2, DT_OS_PLTRELSZ)
    # The import-lib/module tables: modern titles name their libraries/modules with
    # ANONYMIZED EncodeId64 ids (A, B, ...) in the symbol names (NID#A#B); the real
    # names live in these tables: each entry packs
    # {id: u16 (bits 48-63, EncodeId64), version: u16 (32-47), name VA: u32 (0-31)}.
    def encode_id64(in_id):
        in_id = int(in_id) & 0xffff
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-"
        if in_id < 0x40:
            return alphabet[in_id]
        if in_id < 0x1000:
            return alphabet[(in_id >> 6) & 0x3f] + alphabet[in_id & 0x3f]
        return alphabet[(in_id >> 12) & 0x3f] + alphabet[(in_id >> 6) & 0x3f] + alphabet[in_id & 0x3f]
    def parse_id_table(tag):
        out = {}
        for val in dyn_entries.get(tag, []):
            ident = encode_id64((val >> 48) & 0xffff)
            # kyty: id.name = names + (need & 0xffffffff) — a byte offset INTO the strtab
            out[ident] = cstr_strtab(val & 0xffffffff)
        return out
    def cstr_strtab(st_name, cap=4096):
        # strtab is a FILE offset (translated earlier); read through it directly.
        return eread(strtab + st_name, cap).split(b"\0")[0].decode("utf-8", "replace")
    lib_names = parse_id_table(0x61000049) or parse_id_table(0x61000015)
    mod_names = parse_id_table(0x61000045) or parse_id_table(0x6100000f)
    imports = []
    # The PS5 JMPREL entries are NOT standard Elf64_Rela: 24 bytes as
    # {u32 got VA, u32 reserved, u32 type, u32 symbol index, u64 zeros}.
    # The symbol index is at offset 12 (byte-verified on a retail PS5 title, content 01.002.001).
    for r in range(jmprelsz // 24):
        raw = eread(jmprel + r * 24, 24)
        sym_i = struct.unpack_from("<I", raw, 12)[0]
        st_name = struct.unpack("<I", eread(symtab + sym_i * 24, 4))[0]
        name = cstr_strtab(st_name)
        parts = name.split("#")
        library = lib_names.get(parts[1], parts[1]) if len(parts) > 1 else "?"
        module = mod_names.get(parts[2], parts[2]) if len(parts) > 2 else "?"
        imports.append({"nid": parts[0], "library": library, "module": module, "sym": name})
    return imports, {"segments": len(segs), "map": len(map_segs), "elf_base": hex(elf_base),
                     "phdrs": e_phnum, "loads": [(hex(v), hex(f)) for v, f, _, _ in loads],
                     "libraries_named": len(lib_names), "modules_named": len(mod_names)}

def load_inventory(inv_dir):
    inv = {}
    for f in glob.glob(os.path.join(inv_dir, "*.jsonl")):
        try:
            for line in open(f, errors="replace"):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try: d = json.loads(line)
                except json.JSONDecodeError: continue
                nid, name = d.get("nid"), d.get("name")
                if nid and name: inv.setdefault(nid, name)
        except OSError: pass
    return inv

def fetch_inventory_file(lib, inv_dir):
    # Two-step: LIBRARIES.md links to the library's .md page; the page links the
    # firmware-13.60 JSONL. Both cached.
    os.makedirs(inv_dir, exist_ok=True)
    idx = os.path.join(inv_dir, "LIBRARIES.md")
    if not os.path.exists(idx):
        urllib.request.urlretrieve(INV_BASE + "LIBRARIES.md", idx)
    page_rel = None
    for line in open(idx, errors="replace"):
        if f"libraries/{lib.lower()}-" in line:
            mm = re.search(r"\(libraries/([^\)]+\.md)\)", line)
            if mm: page_rel = mm.group(1); break
    if not page_rel:
        return None
    page = os.path.join(inv_dir, page_rel)
    if not os.path.exists(page):
        urllib.request.urlretrieve(INV_BASE + "libraries/" + page_rel, page)
    jsonl_rel = None
    for line in open(page, errors="replace"):
        mm = re.search(r"\((\.\./data/firmware-13\.60/[^\)]+\.jsonl)\)", line)
        if mm: jsonl_rel = mm.group(1); break
    if not jsonl_rel:
        return None
    out = os.path.join(inv_dir, os.path.basename(jsonl_rel))
    if not os.path.exists(out):
        urllib.request.urlretrieve(INV_BASE + jsonl_rel.replace("../", ""), out)
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("title", help="the title's ELF or SELF file")
    ap.add_argument("--kyty-nids", default=None, help="text file of Kyty's registered NIDs (one per line)")
    ap.add_argument("--inventory", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "inventory"))
    ap.add_argument("--title-name", default=None)
    ap.add_argument("--title-id", default=None)
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--out-prefix", default="hle-gap-report")
    a = ap.parse_args()
    imports, mapinfo = parse_title(a.title, 1 << 30)
    print(f"imports: {len(imports)}; container: {mapinfo}", file=sys.stderr)
    inv = load_inventory(a.inventory)
    kyty = set()
    if a.kyty_nids and os.path.exists(a.kyty_nids):
        kyty = {l.strip() for l in open(a.kyty_nids) if l.strip()}
    fetched = []
    by_lib = defaultdict(list)
    for imp in imports:
        by_lib[(imp["library"], imp["module"])].append(imp)
    if not a.no_fetch:
        for (lib, mod) in sorted(by_lib):
            have = any(i["nid"] in inv for i in by_lib[(lib, mod)])
            if not have:
                try:
                    if fetch_inventory_file(lib, a.inventory): fetched.append(lib)
                except Exception as e:
                    print(f"warn: inventory fetch for {lib} failed: {e}", file=sys.stderr)
        if fetched:
            inv = load_inventory(a.inventory)
            print(f"inventory fetched: {', '.join(fetched)}", file=sys.stderr)
    md = [f"# Missing-HLE report: {a.title_name or os.path.basename(a.title)}"
          + (f" ({a.title_id})" if a.title_id else ""), "",
          f"Source: `{a.title}` — container map: {mapinfo}", ""]
    gaps = {"title": a.title_name or os.path.basename(a.title), "title_id": a.title_id,
            "source": a.title, "container": mapinfo, "libraries": [],
            "imports_total": len(imports)}
    by_lib = defaultdict(list)
    for imp in imports:
        by_lib[(imp["library"], imp["module"])].append(imp)
    total_gaps = 0
    for (lib, mod), imps in sorted(by_lib.items()):
        known = sum(1 for i in imps if i["nid"] in kyty)
        missing = len(imps) - known
        total_gaps += missing
        md.append(f"## {lib} [{mod}] — {len(imps)} imports: {known} covered by Kyty, **{missing} missing**")
        md.append("")
        md.append("| NID | Firmware symbol | Kyty |")
        md.append("|---|---|---|")
        entries = []
        for i in sorted(imps, key=lambda x: x["nid"]):
            name = inv.get(i["nid"], "**UNKNOWN NID**")
            covered = i["nid"] in kyty
            md.append(f"| `{i['nid']}` | {name} | {'✓' if covered else '**missing**'} |")
            entries.append({"nid": i["nid"], "firmware_name": name if not name.startswith("**") else None,
                            "covered_by_kyty": covered})
        md.append("")
        gaps["libraries"].append({"library": lib, "module": mod, "imports": len(imps),
                                  "covered_by_kyty": known, "missing": missing, "entries": entries})
    cov = sum(1 for i in imports if i["nid"] in kyty)
    named = sum(1 for i in imports if i["nid"] in inv)
    md.append("## Summary")
    md.append("")
    md.append(f"- Imports: **{len(imports)}** across {len(by_lib)} libraries; Kyty coverage: **{cov}** ({100.0*cov/max(len(imports),1):.0f}%); missing: **{len(imports)-cov}**")
    md.append(f"- Firmware names resolved for {named}/{len(imports)}")
    md.append(f"- The missing NIDs are the HLE work: implement them (the stub skeleton in {a.out_prefix}-stubs.cpp) and the imports resolve.")
    md.append("")
    md.append(f"JSON: {a.out_prefix}.json · Stub skeleton: {a.out_prefix}-stubs.cpp")
    # The Kyty-shaped C++ stub module: per library, LIB_VERSION + LIB_FUNC for each
    # missing NID (firmware name when known) — the diagnosis-to-scaffold step.
    stubs = []
    for lib_data in gaps["libraries"]:
        miss = [e for e in lib_data["entries"] if not e["covered_by_kyty"]]
        if not miss:
            continue
        lib = lib_data["library"]
        ident = re.sub(r"[^A-Za-z0-9_]", "_", lib.removeprefix("lib"))
        stubs.append(f"// {lib} [{lib_data['module']}]: {len(miss)} missing import(s)")
        stubs.append(f"LIB_NAME(\"{lib}\", \"{lib}\");")
        stubs.append("")
        stubs.append(f"LIB_DEFINE(Init{ident}_1) {{")
        for e in miss:
            fn = e["firmware_name"] or f"Stub_{e['nid'].replace('+', '_').replace('-', '_')}"
            stubs.append(f'\tLIB_FUNC("{e["nid"]}", {fn});')
        stubs.append("}")
        stubs.append("")
    if a.out_prefix and stubs:
        open(a.out_prefix + "-stubs.cpp", "w").write("\n".join(stubs))
    if a.out_prefix:
        open(a.out_prefix + ".md", "w").write("\n".join(md))
        json.dump(gaps, open(a.out_prefix + ".json", "w"), indent=2)
        print(f"report written: {a.out_prefix}.md, .json, -stubs.cpp", file=sys.stderr)
    else:
        print("\n".join(md))

if __name__ == "__main__":
    main()
