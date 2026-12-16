# Guest crash triage — input-0x70726f6759 (validation run, Workstream B active)

Offline dump/log analysis only. No GPU runs, no builds, no code edits.
Run dir: `/mnt/hdd/anykyty-test/phase8-20261208/gameplay/input-0x70726f6759/`
(`game.log` 35,736 lines, `breadcrumbs.txt`, `bc-*.txt` ×311,
`frame-profile.txt`, `window.txt`; run `2026-12-10T11:01:57+01:00` →
`11:07:04`, `result.txt rc=0` — the harness still recorded rc=0, but the
guest died with SIGSEGV at `game.log:35699`.)

## Verdict (ranked)

| Rank | Hypothesis | Assessment |
|---|---|---|
| 1 | **(a) Downstream of dependency-blocked / budget skips** (Workstream B) | **Most likely (~60%).** The crash is unique to the only sibling run with dependency-blocked skips, occurs mid-cascade on frame 2960 while the GPU execute thread is skipping dispatches, and siblings without dep-blocked pass this frame easily. Mechanism is indirect (see §5): skipped GPU work leaves guest-visible node/state data stale or never-activated while the emulator fake-completes the submission, and a CPU job worker then virtual-calls a node whose construction/activation never happened (vptr still 0). |
| 2 | (c) Emulator memory bug | Possible (~30%) only in the narrow sense of a lost/stale CPU store to the node's first word. The faulting instruction itself is emulated correctly (§2), sibling runs show equal/heavier write-replay/readback traffic with no such crash, and the node's neighbouring words on the same page (`+0xc0/+0xc4/+0xc8`) read coherently seconds-to-instructions before the fault. |
| 3 | (b) Independent pre-existing guest bug | Unlikely (~10%). Deterministic progression is refuted: 22 of the 31 sibling `prog*` runs pass frame 2959 (many reach 3,000–4,900) without crashing at this site, most with budget-exhaustion skips. A purely guest-local race remains formally possible but would still be triggered by the emulator's changed timing under (a). |

**Honest caveat on (a):** no log line ties a specific skipped shader to the
faulting node's address — dependency-blocked logging carries shader ids
only, no buffer addresses. The producer chain in §5 is identified by
cascade order, not by address matching. What is *directly* proven is:
unique-to-this-workstream correlation + mid-cascade timing + elimination
of (b) by sibling progression + elimination of instruction mis-emulation
by decode. The "which producer" answer is therefore ranked, not proven.

## 1. Crash block (verbatim, `game.log:35699`–35736)

```
[libc] fatal SIGSEGV (code 1) at address 0x00000000000000a0 in thread 97162
  mappings truncated after 4096 entries
  rip 0x00000000054bcd17 app.elf+0x50c0d17
  rax 0x0000000000000000 rbx 0x0000000000000007 rcx 0x0000000000000000 rdx 0x0000000000000000
  rsi 0x0000000024e72907 rdi 0x000000111c0cc6c0 rbp 0x0000000200c2f3e0 rsp 0x0000000200c2f200
  r8 0x0000000200c27a07 r9 0x0000000000000007 r10 0x000000111fdb25c0 r11 0x0000000000000003
  r12 0x0000000000000001 r13 0x0000000024e72907 r14 0x000000111c0cc6c0 r15 0x0000001121e6b9c0
  frame chain from rbp:
    #1 0x0000000005fa6852 app.elf+0x5baa852
    #2 0x0000000008ec0a8c app.elf+0x8ac4a8c
    #3 0x00000000088817bb app.elf+0x84857bb
    #4 0x000000000887c640 app.elf+0x8480640
    #5 0x00007ffff72cd84a libkernel.prx+0xcd84a
  stack words that point at code, from rsp:
    [rsp+0x18] 0x0000000000c2f230 app.elf+0x833230
    [rsp+0x88] 0x00007fffefaf4dca libc.so.6+0xf2dca
    [rsp+0x98] 0x00007ffff4d583ed libc++.so.1+0x713ed
    [rsp+0xa8] 0x00007ffff727d76e libkernel.prx+0x7d76e
    [rsp+0xf8] 0x00007ffff730003e libkernel.prx+0x10003e
    [rsp+0x108] 0x00007ffff730016a libkernel.prx+0x10016a
    [rsp+0x128] 0x00007ffff72ffcc6 libkernel.prx+0xffcc6
    [rsp+0x1e8] 0x0000000005fa6852 app.elf+0x5baa852
    [rsp+0x208] 0x0000000008ec0a8c app.elf+0x8ac4a8c
    [rsp+0x228] 0x00000000088817bb app.elf+0x84857bb
    [rsp+0x2f8] 0x00007ffff72d017a libkernel.prx+0xd017a
    [rsp+0x328] 0x00007ffff4d583ed libc++.so.1+0x713ed
    [rsp+0x338] 0x00007ffff7326943 libkernel.prx+0x126943
    [rsp+0x398] 0x000000000887c640 app.elf+0x8480640
    [rsp+0x3b8] 0x00007ffff72cd84a libkernel.prx+0xcd84a
    [rsp+0x3e8] 0x00007ffff72d246c libkernel.prx+0xd246c
    [rsp+0x2dd8] 0x00007fffefab36b8 libc.so.6+0xb16b8
    [rsp+0x2e08] 0x00007fffefabc493 libc.so.6+0xba493
    [rsp+0x2e38] 0x0000000001000000 app.elf+0xc04000
    [rsp+0x30f8] 0x00007fffefaff6d6 libc.so.6+0xfd6d6
    [rsp+0x3108] 0x00007fffefaff055 libc.so.6+0xfd055
    [rsp+0x3138] 0x00007fffefaedaab libc.so.6+0xebaab
    [rsp+0x3158] 0x00007fffefaede50 libc.so.6+0xebe50
    [rsp+0x3188] 0x00007fffefaec889 libc.so.6+0xea889
```

## 2. Faulting instruction — decode and segment mapping

Private dump segment containing the executable:
`0000_000000400000-00000936C000_p5_executable.bin` (VA base `0x400000`).

Mapping verification (all five PCs checked, not just `rip`):

- Reporter offset = `rip − 0x3fc000` for every frame (e.g.
  `0x54bcd17 − 0x50c0d17 = 0x3fc000`), i.e. the dump's exec LOAD has
  `vaddr − fileoff = 0x4000` and the reporter base is `0x400000−0x4000`.
  The pattern hinted at (0x1000 seen before) is 0x4000 here.
- **Direct dump VA = runtime `rip` works with no delta**: file offset
  `0x54bcd17 − 0x400000 = 0x50bcd17` decodes coherently *and* every frame
  return address lands exactly after a call (§3). The ±0x1000/±0x4000
  shifted candidates decode incoherently / misalign the frame chain.

Fault site (function at `0x54bcbc0`, fault at its +0x157):

```
0x54bcd0f:  vmovd      xmm0, dword ptr [rax + 0x38]   ; rax = P (saved [rsp+0x10])
0x54bcd14:  mov        rax, qword ptr [r14]           ; rax = *E  → 0
>>> 0x54bcd17:  call  qword ptr [rax + 0xa0]          ; target = *(0 + 0xa0) → SIGSEGV 0xa0
```

Bytes `ff 90 a0 00 00 00`. So this is **not** a null struct pointer plus
0xa0 field load: `r14` (E) is a valid, mapped, writable object
(`0x111c0cc6c0`). Execution read and wrote `E+0xc0` and `E+0xc4`
instructions earlier (`mov eax,[r14+0xc0]`; clear bit12; store back;
clear bit5 of `[r14+0xc4]`) without faulting. The fault is a **virtual
call through a null vtable**: `E`'s first qword is 0, slot `0xa0/8 = 20`.

The two sibling slots in the same function confirm the pattern —
bit1 → `call [rax+0xa8]` (slot 21, `xmm0 = [P+0x3c]`),
bit2 → `call [rax+0xb0]` (slot 22) — each guarded by "skip if
`E+0xc0 & 4`", each returning a bool in `al` that clears/keeps the
corresponding pending bit. The instruction is emulated correctly;
there is no mis-decode. Hypothesis (c) as *bad instruction emulation*
is excluded.

## 3. Call chain (each return address verified against a call in the dump)

| Frame | Return PC | Preceding call in dump | Role |
|---|---|---|---|
| #0 fault | `0x54bcd17` | — | `call [rax+0xa0]`, rax=0, in func `0x54bcbc0` |
| #1 | `0x5fa6852` | `0x5fa684d: call 0x54bcbc0` (rdi=`rbx=[this+8]`) | Wrapper: id-lookup via `[rax+0x9c]` before, another lookup + optional notify (`0x5e8a140`) after; sets `[P+0x638]=1` when `[this+0x10]==0` |
| #2 | `0x8ec0a8c` | `0x8ec0a89: call [rax+0x50]` (slot 10, rdi=`align16(obj+0xf)`, rax=`[job+0x18]`) | Generic job-executor wrapper: TLS bookkeeping around the call, afterwards decrements a job refcount and inserts the job into a 1024-slot completion ring (stride `0x3008`) |
| #3 | `0x88817bb` | `0x88817b8: call [r14]` (rdi=r14 job descriptor) | Job worker loop: dequeues a descriptor from a generation-checked ring (`[rsi+rdi*8+0x2008]`, gen at `+8`), prefetches arg pointers `[desc+0x10+i*8]`, `i < byte[desc+0xa]`, calls `*desc` |
| #4 | `0x887c640` | `0x887c63e: call [rbx]` (rbx=thread arg, rdi=`[arg+8]`) | Thread entry trampoline |
| #5 | `libkernel+0xcd84a` | — | libkernel thread start |

So thread 97162 is a **guest job-worker thread** executing a queued job.
Nothing GPU-side is on this stack; the job is CPU work queued by guest
code. (Sibling crashes at `0x887c55a` in runs 6734/673a fault inside this
same worker loop with garbage descriptor registers — the job system is
fragile in this emulator generally, but that is a different site.)

Register reading at the fault (all consistent with the disassembly):

- `r14 = rdi = E = 0x111c0cc6c0` — element being virtual-called (`this`).
- `rax = [E] = 0` — null vptr. `rcx=rdx=0` are dead leftovers.
- `r15 = 0x1121e6b9c0` — parent node R (see §4).
- `r12 = 1` — inner index j=1 … `r11 = 3` — R's active count `[R+0xa8]`.
- `r9 = rbx = 7` — inner pending-mask accumulator (`or r9b,bl` after
  element 0; `mov ebx,r9d` before the call).
- `rsi/r13` low byte `0x07` — this element's mask byte sil =
  `[R+0xb0+j]` (bits 0,1,2 all set); upper bytes are stale register
  garbage (only `sil` was written). `r8` low byte `0x07` likewise
  (`r8b = [P+0x34]`, upper bytes stale — explains `0x200c27a07`).
- `r10 = 0x111fdb25c0` (a heap pointer, *not* the `movzx r10d,r9b`
  outer-index value) proves this iteration entered the inner loop via
  the **rebuild path** jump `0x54bd118 → 0x54bcc5e`, bypassing that
  `movzx`. I.e. the crash is in the *second pass after R's active list
  was rebuilt inside this very call* (§4).

## 4. The dereferenced struct — P / Q / R / E layout

Fault function `0x54bcbc0` (arg `rdi = P`, saved at `[rsp+0x10]`):

- Gate: `byte[P+0x58] == 1` and `dword[P+0x44] != 0`, else early-out
  (which zeroes `[P+0x34]`, `[P+0x38]`, memsets from `P+0x48`).
- Outer loop `i` (`r9`) over `N = [P+0x44]` groups:
  mask `m = byte[P+0x48+i] & byte[Q+0xf0+i]`-processed via
  `[P+0x34]=m` where `Q = [P+0x50]`; skip if `m==0`.
  Group node `R = [Q + i*8 + 0x10]`.
- If `byte[R+0xc9] & 0x20` (**taken in this crash**): rebuild pass at
  `0x54bcfbd` — zero counts `[R+0xa8]`, `[R+0xbc]`, then DFS from root
  `[R + [R+0x10]*8 + 0x20]` over child pointers `[node+0x10+k*8]`
  (`k ≤ dword[node+0x68]`), collecting every node with
  `byte[node+0xc8] != 0` (root/children also gated on
  `byte[+0xc5] & 0x80`) into R's active list:
  `[R+0x58+count*8] = node`, `byte[R+0xb0+count2] = byte[node+0xc8]`,
  set bit0 of `byte[node+0xc2]`, clear `byte[R+0xc9]&0x20` on exit.
- Inner loop `j` (`r12`) over collected `E = [R+0x58+j*8]`, count
  `r11 = [R+0xa8]`:
  `eax = dword[E+0xc0]`; clear bit12, store back;
  `mask_j = byte[R+0xb0+j]`; `r13b = mask_j & m`;
  for each set bit b∈{0,1,2} of `r13b`: clear bit5 of `dword[E+0xc4]`;
  if `!(eax & 4)` call virtual slot `20+b` on E (`this`=E in rdi;
  slot20 gets `xmm0 = float[P+0x38]`, slot21 `float[P+0x3c]`), bool
  return keeps/clears bit b in the running mask; else set bit5 of
  `E+0xc4` and clear bit b directly.
  If the running mask reaches 0 the element is **removed**: counts
  `[R+0xa8]`/`[R+0xbc]` decremented, ptr/mask arrays shifted left
  (AVX maskmov + byte loop), `byte[E+0xc2] &= 0xfe`,
  `byte[E+0xc8] = 0`, same index retried.

Inferred node layout (R and E are the same node class — a tree node
with inline arrays; size ≥ ~0xd0):

```
+0x00  vptr (expected; 0 at crash)
+0x10  ptr[]  children-A (inline; count dword at +0x68 for DFS)
+0x18  ptr    next/chain (traversed in rebuild marking loop)
+0x20  ptr[]  roots?
+0x58  ptr[]  active-list (this function maintains it)
+0xa8  dword  active count
+0xb0  byte[] per-element pending mask (inline)
+0xbc  dword  second count
+0xc0  dword  flags0: bit2 = "do not virtual-call", bit12 cleared per visit
+0xc4  dword  flags1: bit5 set when bit2 path taken; bit15 set on chain nodes
+0xc8  byte   state/mask: !=0 ⇒ collected by rebuild; zeroed on removal
```

P itself is a large object (caller writes `[P+0x638]`): `+0x34` byte
out-mask, `+0x38/+0x3c` floats (the two threshold arguments),
`+0x44` group count, `+0x48` byte[] group masks, `+0x50` Q pointer,
`+0x58` state byte.

**Identification of the fault:** element E (j=1 of R's rebuilt list,
mask byte 7, flags0 bit2 clear) was collected *by this call's rebuild
pass* because `byte[E+0xc8] != 0` at collection time — i.e. E's
state/flags area (`+0xc0..+0xc8`, same page as `+0x00`) was coherent
enough moments earlier to pass every gate — but E's **vptr word is 0**,
so the slot-20 virtual call dereferences `0+0xa0`. A null E pointer
would have faulted earlier at `[E+0xc0]` (`0x54bccb3`); a zeroed stale
page would have failed the `+0xc8 != 0` collection gate. Only the
vptr word is bad.

## 5. Timeline correlation (game.log + breadcrumbs + frame profile)

Counts in this run: `dependency-blocked` **390** (57 unique shaders,
147 indirect/“args?” + 227 direct/“producer data?” + 16 direct/“data?”),
`GPU: skipped` 455 total, `[kyty-sync-budget] … frame budget exhausted`
**692**, `[kyty-gpl] stall` 88 lines ≥0.1 s (468 total stalls).

- **First dependency-blocked skip: line 34102** —
  `skipped direct dispatch 0x54440fa51594a0f0 groups 36x1x1`, immediately
  followed by indirect `0x6d9f6f2cddeeabca`, direct `0xb3c1890e30ad9509`,
  `0x368fb5e940c95104`, `0xbe05498c0fb4cac4`, … The `[kyty-skip]` summary
  in the same window (line 34119, 12.8 s / 192 frames) names the upstream
  producers as **no-pipeline**: `0x2a1be7bc6e4ece70`, `0x9647d08d47d5232e`,
  `0xb3c1890e30ad9509`, `0xbfe7e10794ccfb00`, `0x54440fa51594a0f0`,
  `0x6d9f6f2cddeeabca`, `0x368fb5e940c95104`, `0xbe05498c0fb4cac4`
  (25 dispatches). I.e. Workstream B's dep-blocked skips start as
  *consumers of no-pipeline producer skips within the submissions*.
- **Cascade widens**: line 34417 summary (12.2 s, **0 frames**):
  508 dispatches + 33 draws no-pipeline; top producers
  `0x5dec0a37aba3958c` +96, `0x65ef6f89cd1abc5f` +96,
  `0x0694e576c9f34090` +48. Lines 35315/35573 summaries: 1,117–1,381
  dispatches and 438–646 draws skipped per ~11 s window, **0–1 frames**,
  `0x443c973bf7447b1d` draw +116 total, etc.
- **Budget exhaustion starts line 34196** (graphics-sync
  `0x44af5e331742f655`, `frame_waited 8000 ms, frame_budget 8000 ms`),
  692 lines total (≈16000/15303/14111 ms variants). Memory-pressure
  summaries bracket the cascade: `seconds=162` at line ~34130 →
  `seconds=198` at line 35640; heap1 local usage pinned ≈7.1–7.5 GiB.
- **Breadcrumbs**: 311 periodic snapshots. Last file
  `bc-1796898482.txt` ends at tick **38458**, sub 42011,
  `10429813 ms`; its tail shows the guest still submitting the very
  shaders that are dep-blocked at execute time (`7b387203887cec38`,
  `98c5f94028e214d7`, `b1cb4fcacd3ab998`, `131310dc368fef46`, …).
  Breadcrumbs record submissions, not execute-side skips, so the crash
  tick is only bounded: last `[kyty-gpl] stall` before the crash is
  line 35682 (`@10430365670053` ≈ 10430365 ms, graphics-sync
  `0x4b915d9fe9e242b8`), i.e. crash ≈0.5 s+ of emulator time after the
  last breadcrumb snapshot, tick >38458. The guest was alive and
  submitting right up to the crash.
- **Frame progression**: `frame-profile.txt` — 2959 frames presented;
  frame 2958 took 19.7 s (1984 skipped ops, 256 blocking compiles,
  guest `wait_label` 17.5 s), frame 2959 took 15.7 s (2173 skipped,
  346 blocking compiles, `wait_label` 14.6 s), frame 2960 unfinished
  at crash. `window.txt` FPS counter sticks at `(2959)` repeated.
  `bench.log`: “rendering: failed (4682 skipped operations)”.
- **Crash position**: line 35699, **one line after the last
  dependency-blocked skip** (line 35698, indirect
  `0x7b387203887cec38`). The final 200 lines before the crash contain
  103 `GPU: skipped` lines and no guest progress markers — the crash
  happens mid-cascade, on a job-worker thread, while the execute
  thread is in the dep-blocked/budget skip regime and the main thread
  is parked in label waits.

Sibling comparison (all `input-0x70726f67*` runs, same input):

- **6759 is the only one of 31 siblings with any dependency-blocked skips**
  (390 here, 0 in every sibling).
- Budget-exhaustion alone is common and non-fatal at this site:
  siblings with 100–647 budget lines progress past frame 2959
  (window frame counters up to 4,436 across the sibling set; three exceed 4,000).
  None crashes at `0x54bcd17`. (Other siblings crash elsewhere:
  `0x8fd3a40` ×8, `0x887c55a` ×2, Radeon host crashes, etc. — none at
  this PC.)
- Write-replay/readback traffic is *not* unique to 6759: e.g. 6736's
  last summaries show 10,800 replayed stores and 294 CP readbacks;
  6738 shows 3,389 stores / 265 readbacks — heavier than 6759's final
  window (0 replayed stores at line 35569; 83 other-thread readbacks
  at 35572). A generic coherence bug would be expected to strike
  those runs too.

## 6. Hypothesis analysis

### (a) Downstream of dependency/budget skips — ranked 1

For:

1. **Uniqueness**: only dep-blocked run of 31 siblings and the only crash at
   this PC; crash lands mid-cascade (line 35699, cascade 34102→35698),
   during frames 2958–2960 where ~2,000 ops/frame are skipped and the
   guest main thread spends 14–17 s/frame in `wait_label`.
2. **Progression control**: siblings without dep-blocked (but with
   budget/no-pipeline skips) pass frame 2959 routinely → (b) refuted
   as deterministic, and budget skips alone are exonerated.
3. **Mechanism fit**: the faulting code path is a *rebuild* pass that
   re-collects active nodes gated only by a state byte (`+0xc8 != 0`,
   or `+0xc5 & 0x80`). When Workstream B skips a producer dispatch
   (root cause here: no-pipeline stalls, e.g. `0x5dec0a37aba3958c` ×96,
   `0x65ef6f89cd1abc5f` ×96) and then dep-blocks its consumers, the
   submission is fake-completed: labels complete, the guest proceeds
   believing the GPU work happened, and CPU jobs consume state that
   the skipped work was supposed to activate, retire, or repoint.
   A node whose activation/construction never ran — vptr still 0,
   yet swept up by the rebuild because its state byte is stale/nonzero
   from pool reuse or a partially-updated list — faults exactly as
   observed: every field gate passes, only `*E` is 0.
   A timing variant of the same mechanism: 15–19 s frames distort
   job-thread scheduling so a worker processes P while another thread
   is mid-teardown of E (vptr cleared / pool slot recycled) — a race
   the game's normal frame/label synchronisation would have hidden.

Against / unresolved:

- No address-level link: dep-blocked log lines name shaders, not
  buffers, so the specific producer for E cannot be proven from this
  log. The first-cascade producers (§5, line 34119 set) and the mass
  no-pipeline producers (`0x5dec…`, `0x65ef…`, `0x0694…`) are the
  candidates by order, not by pointer match.
- A GPU dispatch does not write a CPU heap vptr; so "producer output
  skipped ⇒ missing struct" must act through guest-visible state
  (counts/flags/state bytes/pool slots the CPU then trusts), not
  through the vptr word directly. That indirection is plausible for
  the rebuild-gated code above but is not directly logged.

### (b) Independent guest bug — ranked 3

- Refuted as *deterministic progression*: many siblings pass this
  frame and reach 3,000–4,900 frames with no crash here.
- A same-input, same-build guest race (worker vs. teardown) cannot be
  excluded from logs alone, but if it needs the emulator's distorted
  timing/skips to manifest, it collapses into (a) operationally.

### (c) Emulator memory bug — ranked 2

- *Instruction* emulation: excluded — decode is exact, the trap
  address `0+0xa0`, slot arithmetic, and all frame returns check out,
  and the immediately preceding loads/stores to E+0xc0/+0xc4 executed.
- *Coherence* (lost CPU store of the vptr, stale page read):
  possible in principle — the final windows show thousands of
  write-replay/readback operations (line 35311: 2,779 replayed stores,
  209 taken early). But: (i) siblings show equal/heavier coherence
  traffic without this crash; (ii) `[E+0x00]` and the coherent
  `[E+0xc0…+0xc8]` are on the same page, and the rebuild gate
  (`+0xc8 != 0`) plus flag tests passed on that page moments before —
  a stale-page read would have to be word-precise or stale-from-a-
  previous-incarnation, which is contrived; (iii) it would be a
  coincidence that the single coherence failure lands in the single
  dep-blocked run, mid-cascade.

## 7. Minimal fix / mitigation if (a)

1. **Do not dep-block-skip into guest-visible completion.** When a
   producer dispatch is skipped (no-pipeline or frame-budget), its
   consumers must not be silently skipped-and-fake-completed if the
   producer's output can be read back by CPU code (label-synchronised
   buffers). Minimal form: treat a would-be dep-blocked consumer
   whose producer was skipped as *blocking-required* — wait for the
   producer's pipeline and execute the chain — instead of skipping.
   In this run that means the first-cascade producers at line 34119
   (notably `0x54440fa51594a0f0`, `0x6d9f6f2cddeeabca`,
   `0xb3c1890e30ad9509`) and the mass producers `0x5dec0a37aba3958c` /
   `0x65ef6f89cd1abc5f` / `0x0694e576c9f34090` would stall-compile
   rather than poison downstream state.
2. **Cheapest mitigation / A-B check**: run 6759's exact input with
   Workstream B dependency-blocked skipping disabled (budget/no-
   pipeline behaviour unchanged). Siblings predict it passes frame
   2960; if it does, (a) is confirmed operationally and (c) is dead.
3. **Diagnostic to add (next run, not needed for the verdict)**:
   log, for each dep-blocked skip, the consumer's read/write buffer
   VA ranges, and log CPU readback faults whose range intersects a
   skipped producer's output. That turns the next occurrence (if any)
   from order-based inference into an address-matched proof, and
   identifies the exact producer shader for this node class.

No guest-side fix is possible (shipped binary; the guest legitimately
trusts that completed labels mean GPU work happened).
