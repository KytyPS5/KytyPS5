#!/usr/bin/env python3
"""Recover AGC (libSceAgc / libSceAgcDriver) PLT stubs and direct call sites
from a raw loaded-memory dump (PS5 executable + SPRX segments).

Derived facts only: this scanner prints VAs, counts and <=6-instruction
byte-pattern summaries. It never copies dump bytes into the repo.

Method (streaming / bounded):
  1. Segment inventory from dump filenames (VA ranges); magic check.
  2. GOT/IAT scan: 8-aligned qwords in the *data* executable segments
     (all except the RX/text segment) whose value lies in the
     libSceAgc / libSceAgcDriver VA ranges derived from the SPRX segment
     files. Uses numpy if available, else a stdlib array loop.
  3. Stub scan over the executable text segment: `FF 25 disp32`
     (jmp *rip+disp) whose target is one of those GOT slots. Also records
     the PLT trailer `68 imm32 E9 rel32` (push index; jmp resolver).
     Direct-to-GOT `FF 15` calls and `48 B8 imm64` movabs are counted too
     (expected zero; inter-module rel32 cannot reach the SPRX range).
  4. Call scan over the text segment: `E8 rel32` (primary) and `E9 rel32`
     (supplementary) whose target is a recovered stub VA. Chunked reads
     with a 16-byte carry; matches near a chunk edge are deferred, never
     double-counted or missed.
  5. Optional SPRX-side byte-pattern summary per stub target (small
     seek/read windows only; capstone used if importable, else byte
     patterns).

Usage:
  python3 scan_agc_callsites.py [--dump DIR] [--top N] [--examples N]
                                [--json PATH] [--no-sprx-patterns]
"""

import argparse
import glob
import json
import os
import re
import struct
import sys
from array import array
from collections import Counter, defaultdict

SEG_RE = re.compile(r"_([0-9A-Fa-f]{12})-([0-9A-Fa-f]{12})_")
CHUNK = 4 * 1024 * 1024
CARRY = 16  # > longest pattern inspected (movabs = 12 bytes)


def seg_info(path):
    m = SEG_RE.search(os.path.basename(path))
    if not m:
        return None
    lo, hi = int(m.group(1), 16), int(m.group(2), 16)
    return {"lo": lo, "hi": hi, "path": path, "name": os.path.basename(path),
            "size": hi - lo}


def load_segments(dump, pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(dump, pattern))):
        s = seg_info(p)
        if s:
            out.append(s)
    out.sort(key=lambda s: s["lo"])
    return out


def read_at(seg, va, n):
    with open(seg["path"], "rb") as fh:
        fh.seek(va - seg["lo"])
        return fh.read(n)


def seg_containing(segs, va):
    for s in segs:
        if s["lo"] <= va < s["hi"]:
            return s
    return None


def module_ranges(sprx_segs_agc, sprx_segs_drv):
    def rng(segs, label):
        if not segs:
            return None
        lo = min(s["lo"] for s in segs)
        hi = max(s["hi"] for s in segs)
        contiguous = sum(s["size"] for s in segs) == hi - lo
        return {"label": label, "lo": lo, "hi": hi, "contiguous": contiguous,
                "segments": len(segs)}
    return [r for r in (rng(sprx_segs_drv, "libSceAgcDriver"),
                        rng(sprx_segs_agc, "libSceAgc")) if r]


def in_ranges(value, ranges):
    for r in ranges:
        if r["lo"] <= value < r["hi"]:
            return r["label"]
    return None


def scan_got(exec_segs, text_lo, ranges):
    """8-aligned qwords in non-text exec segments pointing into ranges."""
    got = {}  # got_va -> (target_va, module)
    try:
        import numpy as np
        have_np = True
    except Exception:
        have_np = False
    for seg in exec_segs:
        if seg["lo"] == text_lo:
            continue  # GOT/IAT lives in data/rodata, not the RX text segment
        with open(seg["path"], "rb") as fh:
            off = 0
            while True:
                buf = fh.read(CHUNK)
                if not buf:
                    break
                n = len(buf) // 8 * 8
                if have_np:
                    arr = np.frombuffer(buf[:n], dtype="<u8")
                    mask = np.zeros(arr.shape, dtype=bool)
                    for r in ranges:
                        mask |= (arr >= r["lo"]) & (arr < r["hi"])
                    for i in np.where(mask)[0]:
                        va = seg["lo"] + off + int(i) * 8
                        tgt = int(arr[i])
                        got[va] = (tgt, in_ranges(tgt, ranges))
                else:
                    a = array("Q")
                    a.frombytes(buf[:n])
                    if sys.byteorder != "little":
                        a.byteswap()
                    for i, q in enumerate(a):
                        mod = in_ranges(q, ranges)
                        if mod:
                            got[seg["lo"] + off + i * 8] = (q, mod)
                off += len(buf)
    return got


def iter_text_windows(seg):
    """Yield (chunk_bytes, chunk_base_va, final_flag) with carry handling.

    Caller processes match starts i < len(chunk)-CARRY (or all on final),
    so each VA is considered exactly once.
    """
    carry = b""
    fileoff = 0
    with open(seg["path"], "rb") as fh:
        while True:
            buf = fh.read(CHUNK)
            if not buf:
                break
            chunk = carry + buf
            base = seg["lo"] + fileoff - len(carry)
            yield chunk, base, False
            carry = chunk[-CARRY:]
            fileoff += len(buf)
    if carry:
        yield carry, seg["lo"] + fileoff - len(carry), True


def scan_text(seg, got, ranges):
    got_set = set(got)
    stubs = {}           # stub_va -> dict(got_va, target, module, push, resolver)
    ff15_hits = []       # direct call *GOT to AGC (expected: none)
    movabs_hits = []     # mov rax,imm64 into AGC range (expected: none)
    for chunk, base, final in iter_text_windows(seg):
        limit = len(chunk) if final else len(chunk) - CARRY

        def limit_pos(i):
            return i < limit

        # FF 25 disp32 : jmp *rip+disp  (PLT stub proper)
        start = 0
        while True:
            i = chunk.find(b"\xff\x25", start)
            if i < 0 or i + 6 > len(chunk):
                break
            if limit_pos(i):
                disp = struct.unpack_from("<i", chunk, i + 2)[0]
                va = base + i
                tgt_slot = va + 6 + disp
                if tgt_slot in got_set and va not in stubs:
                    target, module = got[tgt_slot]
                    push = resolver = None
                    if chunk[i + 6:i + 7] == b"\x68" and chunk[i + 11:i + 12] == b"\xe9":
                        push = struct.unpack_from("<I", chunk, i + 7)[0]
                        rdisp = struct.unpack_from("<i", chunk, i + 12)[0]
                        resolver = va + 16 + rdisp
                    stubs[va] = {"got_va": tgt_slot, "target": target,
                                 "module": module, "push_index": push,
                                 "resolver": resolver}
            start = i + 1
        # FF 15 disp32 : call *rip+disp directly to GOT (bypasses PLT)
        start = 0
        while True:
            i = chunk.find(b"\xff\x15", start)
            if i < 0 or i + 6 > len(chunk):
                break
            if limit_pos(i):
                disp = struct.unpack_from("<i", chunk, i + 2)[0]
                va = base + i
                if va + 6 + disp in got_set:
                    ff15_hits.append(va)
            start = i + 1
        # 48 B8 imm64 : movabs rax, imm (direct SPRX address materialisation)
        start = 0
        while True:
            i = chunk.find(b"\x48\xb8", start)
            if i < 0 or i + 12 > len(chunk):
                break
            if limit_pos(i):
                imm = struct.unpack_from("<Q", chunk, i + 2)[0]
                if in_ranges(imm, ranges):
                    movabs_hits.append(base + i)
            start = i + 1
    return stubs, ff15_hits, movabs_hits


def scan_calls(seg, stub_set):
    calls = defaultdict(list)   # E8 rel32
    jmps = defaultdict(list)    # E9 rel32 (supplementary)
    for chunk, base, final in iter_text_windows(seg):
        limit = len(chunk) if final else len(chunk) - CARRY
        for opcode, table in ((b"\xe8", calls), (b"\xe9", jmps)):
            start = 0
            while True:
                i = chunk.find(opcode, start)
                if i < 0 or i + 5 > len(chunk):
                    break
                if i < limit:
                    disp = struct.unpack_from("<i", chunk, i + 1)[0]
                    va = base + i
                    tgt = va + 5 + disp
                    if tgt in stub_set:
                        table[tgt].append(va)
                start = i + 1
    return calls, jmps


def sprx_pattern(sprx_segs_all, target):
    """Byte-pattern summary (capstone-independent) for one SPRX target."""
    seg = seg_containing(sprx_segs_all, target)
    if seg is None:
        return {"error": "target outside SPRX segments"}
    code = read_at(seg, target, 2048)
    m = re.search(rb"\xcc{6,}", code)
    extent = m.start() if m else None
    out = {"head_hex": code[:16].hex(), "extent_to_int3_run": extent}
    if extent is not None and extent <= 6 and code[0:1] == b"\xb8" and code[5:6] == b"\xc3":
        out["pattern"] = "const_ret"
        out["const"] = struct.unpack_from("<I", code, 1)[0]
    elif code[:3] == b"\x8d\x04\xbd" and code[7:8] == b"\xc3":
        out["pattern"] = "lea_ret_arg_times_4"  # lea eax,[rdi*4]; ret shape
    elif extent == 7 and code[:2] == b"\x31\xc0":
        out["pattern"] = "xor_eax_byte_write_ret"
    elif code[:1] == b"\xe9":
        disp = struct.unpack_from("<i", code, 1)[0]
        out["pattern"] = "tail_jmp_wrapper"
        out["jmp_target"] = target + 5 + disp
    elif b"\x81\x3e1234" in code[:16]:
        out["pattern"] = "patch_desc_magic_check_1234"
    elif b"\x0c\x00\x6c\x8a" in code[:32]:
        out["pattern"] = "invalid_packet_0x8a6c000c_family"
    elif extent is None:
        out["pattern"] = "large_or_no_int3_run_in_2048B"
    else:
        out["pattern"] = "substantial_function"
    # error-code immediates (mov eax, 0x8a6cXXXX) in the first 96 bytes
    imms = set()
    for mm in re.finditer(rb"\xb8(.\x00\x6c\x8a)", code[:96], re.S):
        imms.add(0x8A6C0000 + mm.group(1)[0])
    if imms:
        out["error_immediates"] = [hex(x) for x in sorted(imms)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", default="/mnt/hdd/ps5_dump_gta")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--examples", type=int, default=5)
    ap.add_argument("--json", default=None, help="write derived stats JSON here")
    ap.add_argument("--no-sprx-patterns", action="store_true")
    args = ap.parse_args()

    exec_segs = load_segments(args.dump, "000*_executable.bin")
    agc_segs = [s for s in load_segments(args.dump, "*_libSceAgc.sprx.bin")]
    drv_segs = [s for s in load_segments(args.dump, "*_libSceAgcDriver.sprx.bin")]
    # glob overlap: libSceAgcDriver matches *_libSceAgc.sprx.bin? No (suffix
    # differs), but keep the classes disjoint defensively.
    agc_segs = [s for s in agc_segs if "Driver" not in s["name"]]
    ranges = module_ranges(agc_segs, drv_segs)
    sprx_all = sorted(agc_segs + drv_segs, key=lambda s: s["lo"])

    print("== segments (loaded images; magic is NOT ELF) ==")
    for label, segs in (("executable", exec_segs), ("libSceAgc", agc_segs),
                        ("libSceAgcDriver", drv_segs)):
        for s in segs:
            with open(s["path"], "rb") as fh:
                magic = fh.read(4).hex()
            print(f"  {label:16s} {s['lo']:#x}-{s['hi']:#x} size={s['size']:#x} "
                  f"head={magic} {s['name']}")
    for r in ranges:
        print(f"  range {r['label']}: {r['lo']:#x}-{r['hi']:#x} "
              f"contiguous={r['contiguous']} segments={r['segments']}")

    # Text segment = executable segment whose name carries the p5 (RX) tag;
    # fall back to the largest segment if the tag is absent.
    text_seg = next((s for s in exec_segs if "_p5_" in s["name"]), None) or \
        max(exec_segs, key=lambda s: s["size"])
    print(f"  text segment: {text_seg['lo']:#x}-{text_seg['hi']:#x} {text_seg['name']}")

    got = scan_got(exec_segs, text_seg["lo"], ranges)
    print(f"\n== GOT/IAT entries pointing into AGC ranges: {len(got)} ==")
    for va in sorted(got):
        tgt, mod = got[va]
        print(f"  GOT {va:#x} -> {tgt:#x} ({mod})")

    stubs, ff15_hits, movabs_hits = scan_text(text_seg, got, ranges)
    print(f"\n== PLT stubs (FF25 -> AGC GOT): {len(stubs)} ==")
    print(f"  direct FF15 call-to-GOT sites: {len(ff15_hits)}; "
          f"movabs-to-AGC sites: {len(movabs_hits)}")
    stub_vas = sorted(stubs)
    if stub_vas:
        strides = Counter(b - a for a, b in zip(stub_vas, stub_vas[1:]))
        resolvers = Counter(stubs[s]["resolver"] for s in stub_vas)
        pushes = [stubs[s]["push_index"] for s in stub_vas]
        page_counts = Counter(s >> 12 for s in stub_vas)
        print(f"  stub cluster: {stub_vas[0]:#x}..{stub_vas[-1]:#x} "
              f"strides={dict(strides)} pages="
              f"{ {hex(k << 12): v for k, v in sorted(page_counts.items())} }")
        print(f"  resolver(s): { {hex(k) if k else k: v for k, v in resolvers.items()} } "
              f"push_index range: {min(p for p in pushes if p is not None)}.."
              f"{max(p for p in pushes if p is not None)}")

    calls, jmps = scan_calls(text_seg, set(stubs))
    total_calls = sum(len(v) for v in calls.values())
    total_jmps = sum(len(v) for v in jmps.values())
    by_module = Counter()
    for stub_va, sites in calls.items():
        by_module[stubs[stub_va]["module"]] += len(sites)
    print(f"\n== direct E8 call-rel32 sites to AGC stubs: {total_calls} "
          f"({len(calls)} distinct stubs) ==")
    print(f"  by module: {dict(by_module)}")
    print(f"  supplementary E9 jmp-rel32 to stubs: {total_jmps} "
          f"({len(jmps)} distinct stubs)")
    zero = [s for s in stub_vas if s not in calls]
    print(f"  stubs with zero E8 calls: {[hex(s) for s in zero]}")

    order = sorted(stubs, key=lambda s: -len(calls.get(s, ())))
    patterns = {}
    if not args.no_sprx_patterns:
        for s in stub_vas:
            patterns[s] = sprx_pattern(sprx_all, stubs[s]["target"])

    print(f"\n== top {args.top} targets by E8 call-site count ==")
    print("  rank stub_va        got_va        sprx_target     module           "
          "calls  pattern")
    rows = []
    for rank, s in enumerate(order[:args.top], 1):
        st = stubs[s]
        pat = patterns.get(s, {})
        pat_s = pat.get("pattern", "-")
        if pat_s == "const_ret":
            pat_s += f"(0x{pat['const']:x})"
        print(f"  {rank:<4} {s:#014x}  {st['got_va']:#014x}  {st['target']:#014x}  "
              f"{st['module']:<16} {len(calls.get(s, ())):<6} {pat_s}")
        print(f"       examples: {[hex(x) for x in calls.get(s, [])[:args.examples]]}")

    for rank, s in enumerate(order, 1):
        st = stubs[s]
        row = {"rank": rank, "stub_va": hex(s), "got_va": hex(st["got_va"]),
               "sprx_target": hex(st["target"]), "module": st["module"],
               "push_index": st["push_index"],
               "resolver": hex(st["resolver"]) if st["resolver"] else None,
               "call_count": len(calls.get(s, ())),
               "call_examples": [hex(x) for x in calls.get(s, [])[:args.examples]],
               "jmp_count": len(jmps.get(s, ())),
               "jmp_examples": [hex(x) for x in jmps.get(s, [])[:args.examples]]}
        if s in patterns:
            p = dict(patterns[s])
            if "jmp_target" in p:
                p["jmp_target"] = hex(p["jmp_target"])
            if "const" in p:
                p["const"] = hex(p["const"])
            row["sprx_pattern"] = p
        rows.append(row)

    summary = {
        "ranges": [{**r, "lo": hex(r["lo"]), "hi": hex(r["hi"])} for r in ranges],
        "text_segment": {"lo": hex(text_seg["lo"]), "hi": hex(text_seg["hi"])},
        "got_entries": len(got),
        "stubs": len(stubs),
        "stub_cluster": [hex(stub_vas[0]), hex(stub_vas[-1])] if stub_vas else None,
        "total_e8_calls": total_calls,
        "distinct_stubs_called": len(calls),
        "total_e9_jmps_to_stubs": total_jmps,
        "ff15_direct_got_calls": len(ff15_hits),
        "movabs_to_agc": len(movabs_hits),
        "calls_by_module": dict(by_module),
        "zero_call_stubs": [hex(s) for s in zero],
        "targets": rows,
    }
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(summary, fh, indent=1)
        print(f"\nwrote {args.json} ({len(rows)} stub rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
